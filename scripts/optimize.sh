#!/usr/bin/env bash
set -euo pipefail

# GPT Prompt Optimizer wrapper script
#
# Usage:
#   ./scripts/optimize.sh "Your prompt here"
#   ./scripts/optimize.sh "Your prompt" --mode pro
#   ./scripts/optimize.sh "Your prompt" --check conflicts
#   ./scripts/optimize.sh "Your prompt" --changes "make it concise"
#
# The script auto-adds --json, so the caller always gets structured output.
#
# ── Authentication & billing ─────────────────────────────────────────────
# The Azure OpenAI ENDPOINT decides which subscription is billed, and the
# IDENTITY decides who is calling. This wrapper resolves auth in this order and
# always echoes the resolved endpoint + identity to stderr before calling, so the
# billing target is never a surprise:
#
#   1. AZURE_OPENAI_API_KEY env or --api-key <key>       (direct key)
#   2. Service principal env vars (AZURE_CLIENT_ID +
#      AZURE_TENANT_ID + AZURE_CLIENT_SECRET/cert)        (unattended Entra ID)
#   3. Linux `az login` (this WSL/host)                   (AzureCliCredential)
#   4. WSL bridge: a token from the Windows `az` via       (work account that
#      powershell.exe                                       passes conditional access)
#
# The WSL bridge exists because Microsoft work accounts are often blocked by
# Conditional Access when logging in from the unmanaged Linux side of WSL
# (AADSTS53003), but succeed on the managed Windows host. When the Linux `az`
# isn't logged in, we borrow a short-lived Entra token from the Windows `az`
# (already signed in as your work account) and use it for this call only.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

# Load configuration from .env (endpoint, OPTIMIZER_AUTH, subscription, model)
# without overriding anything already set in the environment. This runs before
# auth resolution so a .env can declare the default identity + billing target.
if [[ -f "$PROJECT_DIR/.env" ]]; then
    while IFS= read -r line || [[ -n "$line" ]]; do
        line="${line%$'\r'}"
        [[ -z "$line" || "$line" == \#* || "$line" != *=* ]] && continue
        key="${line%%=*}"; val="${line#*=}"
        key="${key//[[:space:]]/}"
        [[ -z "$key" ]] && continue
        if [[ -z "${!key:-}" ]]; then export "$key=$val"; fi
    done < "$PROJECT_DIR/.env"
fi

args=("$@")
have_api_key_flag=false
if [[ " ${args[*]} " == *" --api-key "* ]]; then
    have_api_key_flag=true
fi

is_wsl() { grep -qiE "(microsoft|wsl)" /proc/version 2>/dev/null; }

sp_creds_present() {
    [[ -n "${AZURE_CLIENT_ID:-}" && -n "${AZURE_TENANT_ID:-}" \
       && ( -n "${AZURE_CLIENT_SECRET:-}" || -n "${AZURE_CLIENT_CERTIFICATE_PATH:-}" ) ]]
}

# Resolve the endpoint purely for the informational preflight (Python re-reads it).
resolve_endpoint() {
    if [[ -n "${AZURE_OPENAI_ENDPOINT:-}" ]]; then
        echo "$AZURE_OPENAI_ENDPOINT"
    elif [[ -f "$PROJECT_DIR/.env" ]]; then
        grep -E '^AZURE_OPENAI_ENDPOINT=' "$PROJECT_DIR/.env" | head -1 | cut -d= -f2-
    fi
}

auth_mode="none"
auth_identity="unknown"

# OPTIMIZER_AUTH lets you force a path instead of auto-detecting:
#   auto (default) | windows | az | key | sp
auth_pref="${OPTIMIZER_AUTH:-auto}"

want() { [[ "$auth_pref" == "auto" || "$auth_pref" == "$1" ]]; }

use_windows_bridge() {
    is_wsl && command -v powershell.exe &>/dev/null || return 1
    local sub_arg=""
    if [[ -n "${OPTIMIZER_AZ_SUBSCRIPTION:-}" ]]; then
        sub_arg="--subscription \"$OPTIMIZER_AZ_SUBSCRIPTION\""
    fi
    local win_token win_user
    win_token="$(powershell.exe -NoProfile -Command \
        "az account get-access-token --resource https://cognitiveservices.azure.com $sub_arg --query accessToken -o tsv" \
        2>/dev/null | tr -d '\r' | tr -d '[:space:]')"
    win_user="$(powershell.exe -NoProfile -Command \
        "az account show --query user.name -o tsv" 2>/dev/null | tr -d '\r' | tr -d '[:space:]')"
    [[ -n "$win_token" ]] || return 1
    export AZURE_OPENAI_API_KEY="$win_token"
    auth_mode="wsl_windows_bridge"
    auth_identity="${win_user:-Windows az work account} (via powershell.exe)"
}

# Forced Windows bridge takes precedence when explicitly requested.
if [[ "$auth_pref" == "windows" ]]; then
    use_windows_bridge || true
fi

if [[ "$auth_mode" == "none" ]] && want key \
   && { [[ "$have_api_key_flag" == true || -n "${AZURE_OPENAI_API_KEY:-}" ]]; }; then
    auth_mode="api_key"
    auth_identity="API key"
elif [[ "$auth_mode" == "none" ]] && want sp && sp_creds_present; then
    auth_mode="service_principal"
    auth_identity="service principal ${AZURE_CLIENT_ID}"
elif [[ "$auth_mode" == "none" ]] && want az && az account show &>/dev/null; then
    auth_mode="az_cli"
    auth_identity="$(az account show --query user.name -o tsv 2>/dev/null || echo 'az login')"
elif [[ "$auth_mode" == "none" ]] && want windows; then
    use_windows_bridge || true
fi

if [[ "$auth_mode" == "none" ]]; then
    echo "Error: no usable Azure credential found. Options:" >&2
    echo "  - Run 'az login' in this shell, or" >&2
    echo "  - (WSL) run 'az login' on the Windows side so powershell.exe az is signed in, or" >&2
    echo "  - Set AZURE_OPENAI_API_KEY / pass --api-key <key>, or" >&2
    echo "  - Set service-principal env vars (AZURE_CLIENT_ID/AZURE_TENANT_ID/AZURE_CLIENT_SECRET)." >&2
    exit 1
fi

# Check python is available
if ! command -v python &>/dev/null; then
    echo "Error: python not found. Install Python 3.10+ first." >&2
    exit 1
fi

# Check package is installed, install if missing
if ! python -c "import gpt_optimizer" &>/dev/null; then
    echo "Installing gpt-optimizer..." >&2
    pip install -e "$PROJECT_DIR" --quiet
fi

# Preflight: make the billing target unmistakable (stderr, never the token).
endpoint="$(resolve_endpoint)"
echo "-> optimizer auth: ${auth_mode} | identity: ${auth_identity}" >&2
echo "-> optimizer endpoint (billed): ${endpoint:-<unset! set AZURE_OPENAI_ENDPOINT>}" >&2

# Add --json if not already present
if [[ ! " ${args[*]} " =~ " --json " ]]; then
    args+=("--json")
fi

cd "$PROJECT_DIR"
exec python -m gpt_optimizer "${args[@]}"
