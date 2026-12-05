"""PreToolUse guard for commands and file edits that broke things before (see data_campaign/LESSONS.md).

- `pkill -f` / `pgrep -f`: a pattern that also occurs in the tool's own command line kills or matches the tool's
  shell (self-matching waiters ran for days). Use `ps -eo pid,args | awk '/[p]attern/'` and kill by PID.
- `git add -A` / `--all` / `git add .`: stages other agents' work and the `.venv` symlink. Use explicit paths.
- `git push`: requires explicit user approval.
- Secrets: blocks API keys/private key blocks in commands or edits, and commands printing `secrets.json`/`api_keys.json`.
- Zenodo while blocked: if REVIEW/ZENODO_BLOCKED exists, block commands that contact zenodo.org or download a
  dataset registered with the Zenodo source. Never work around a block; delete the file only after a human checks.

Supports both Claude Code (`tool_name`/`tool_input`, exit code 2 on block) and Antigravity (`toolCall`, JSON
`{"decision": "deny"|"allow"}` on stdout). The checks are heuristic.
"""
import glob
import json
import os
import re
import sys

REVIEW = "/data_storage/gu08wuvu/datasets/tmp/review"
ZENODO_FLAG = os.path.join(REVIEW, "ZENODO_BLOCKED")
LOCAL_DATASETS_DIR = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "..", "cnsp_datasets", "datasets")
)
DATASETS_DIRS = (
    LOCAL_DATASETS_DIR,
    "/home/gu08wuvu/cnsp_datasets/cnsp_datasets/datasets",  # one dataset.json per dataset folder
)

# Only where the word starts a command (line start, after ; & | `, `$(`, `!`, or a shell keyword), so commit messages
# and echoed text that merely mention these commands are not blocked.
CMD_START = r"(?:^|[;&|`]|\$\(|!|\b(?:do|then|else|until|while|if|sudo|nohup|setsid|exec)\b)\s*"
KILL = re.compile(CMD_START + r"(?:pkill|pgrep)\b[^|;&\n]*\s-[a-zA-Z]*f[a-zA-Z]*\b", re.M)
GIT_ADD_ALL = re.compile(
    CMD_START + r"git\b(?:\s+-C\s+(?:\"[^\"]+\"|'[^']+'|\S+))?\s+add\b[^|;&\n]*(?:\s-A\b|\s--all\b|\s\.(?:\s|$))",
    re.M,
)
GIT_PUSH = re.compile(CMD_START + r"git\b(?:\s+-C\s+(?:\"[^\"]+\"|'[^']+'|\S+))?\s+push\b", re.M)
SECRET_FILE_READ = re.compile(
    CMD_START + r"(?:cat|head|tail|less|more|grep|rg|awk|sed|bat|jq)\b[^|;&\n]*(?:secrets\.json|api_keys\.json)",
    re.M,
)

SECRET_PATTERNS = (
    ("Anthropic API key", re.compile(r"sk-ant-[A-Za-z0-9_-]{16,}")),
    ("OpenAI API key", re.compile(r"sk-proj-[A-Za-z0-9_-]{20,}")),
    ("GitHub token", re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{20,}")),
    ("GitLab token", re.compile(r"\bglpat-[A-Za-z0-9_-]{16,}")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}")),
    ("AWS access key ID", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("private key block", re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----")),
)


def _mask_non_shell_quotes(cmd):
    """Replace quoted string bodies with spaces so commit messages/echo text don't false-positive.

    Quoted strings immediately following `sh -c` / `bash -c` / `zsh -c` are unwrapped.
    """
    out = []
    i = 0
    n = len(cmd)
    shell_c = re.compile(r"(?:^|\s)(?:sh|bash|zsh)\s+-[a-zA-Z]*c\s+$")
    while i < n:
        ch = cmd[i]
        if ch in ("'", '"'):
            quote = ch
            j = i + 1
            while j < n:
                if cmd[j] == "\\" and quote == '"' and j + 1 < n:
                    j += 2
                    continue
                if cmd[j] == quote:
                    break
                j += 1
            prefix = "".join(out[-24:])
            inner = cmd[i + 1 : j]
            if shell_c.search(prefix):
                out.append(";" + inner + " ")
            else:
                out.append(quote + (" " * len(inner)) + (quote if j < n else ""))
            i = j + 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _find_secret(text):
    for label, pattern in SECRET_PATTERNS:
        if pattern.search(text):
            return label
    return None


def block(msg, mode="claude"):
    if mode == "agy":
        print(json.dumps({"decision": "deny", "reason": msg}))
        sys.exit(0)
    print(msg, file=sys.stderr)
    sys.exit(2)


def allow(mode="claude"):
    if mode == "agy":
        print(json.dumps({"decision": "allow"}))
    sys.exit(0)


def zenodo_datasets():
    names = set()
    for base in DATASETS_DIRS:
        for path in glob.glob(os.path.join(base, "*", "dataset.json")):
            try:
                with open(path) as fh:
                    downloads = json.load(fh).get("downloads") or {}
            except (OSError, ValueError, AttributeError):
                continue
            names |= {k for k, v in downloads.items() if isinstance(v, dict) and v.get("source") == "zenodo"}
    return names


NET_CMD = re.compile(CMD_START + r"(?:curl|wget|http|aria2c|lftp)\b", re.M)
NET_PY = re.compile(r"\b(?:requests\.|urlopen|urllib|httpx|download_dataset|download_retry|DataDownloader)\b")


def contacts_zenodo(cmd):
    """A network tool aimed at zenodo.org, or a downloader run on a Zenodo-registered dataset.

    Text that only mentions Zenodo (commit messages, echo, doc edits) is allowed."""
    low = cmd.lower()
    if "zenodo.org" in low and (NET_CMD.search(cmd) or NET_PY.search(cmd)):
        return True
    return bool(NET_PY.search(cmd)) and any(re.search(r"\b{}\b".format(re.escape(n)), cmd) for n in zenodo_datasets())


def check(cmd, mode="claude"):
    secret_label = _find_secret(cmd)
    if secret_label:
        block(f"Blocked: command contains what looks like a {secret_label}. Never pass or log secrets.", mode)
    scanned = _mask_non_shell_quotes(cmd)
    if SECRET_FILE_READ.search(scanned):
        block("Blocked: never print or cat secrets.json or api_keys.json; use cnsp_datasets.config.get_secret().", mode)
    if KILL.search(scanned):
        block("Blocked: `pkill -f`/`pgrep -f` can match this tool's own shell. Find the PID with "
              "`ps -eo pid,args | awk '/[p]attern/'` and kill it by PID.", mode)
    if GIT_ADD_ALL.search(scanned):
        block("Blocked: `git add -A`/`--all`/`.` stages other agents' work and .venv. Stage explicit paths "
              "(`git add -- <paths>`).", mode)
    if GIT_PUSH.search(scanned):
        block("Blocked: `git push` requires explicit user approval. Report the branch and commits instead.", mode)
    if os.path.exists(ZENODO_FLAG) and contacts_zenodo(cmd):
        block(f"Blocked: Zenodo has blocked this server ({ZENODO_FLAG}). Never work around a block; ask the "
              "user, and delete the flag only after access has been checked by hand.", mode)


def check_texts(texts, mode="claude"):
    for text in texts:
        secret_label = _find_secret(text)
        if secret_label:
            block(f"Blocked: edit contains what looks like a {secret_label}. Secrets never go in files.", mode)


def main():
    event = json.load(sys.stdin)
    if "toolCall" in event:
        tc = event.get("toolCall") or {}
        name = tc.get("name", "")
        args = tc.get("args") or {}
        if name == "run_command":
            check(args.get("CommandLine") or args.get("command") or "", "agy")
        elif name in ("write_file", "edit_file"):
            texts = [str(args.get(k, "")) for k in ("Content", "Replacement", "Target")]
            texts += [str(e.get("Replacement", "")) for e in args.get("Edits") or []]
            check_texts(texts, "agy")
        allow("agy")

    tool_name = event.get("tool_name", "")
    tool_input = event.get("tool_input") or {}
    if tool_name == "Bash":
        check(tool_input.get("command", ""), "claude")
    elif tool_name in ("Write", "Edit", "MultiEdit", "NotebookEdit"):
        texts = [str(tool_input.get(k, "")) for k in ("content", "new_string", "new_source")]
        texts += [str(e.get("new_string", "")) for e in tool_input.get("edits") or []]
        check_texts(texts, "claude")
    allow("claude")


if __name__ == "__main__":
    main()
