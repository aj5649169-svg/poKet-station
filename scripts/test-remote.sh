#!/usr/bin/env bash
# Remote worker probe refusal paths.
#
# A successful remote probe needs an SSH server and a real phone; this host has
# neither, so the success path is NOT RUN. What runs here is the authentication
# gate: without a pinned fingerprint, with a malformed fingerprint, or without
# the trusted known_hosts file, the controller refuses before it can reach a
# worker. The unit tests additionally prove the refusal happens before any
# connection attempt.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${ROOT}/target/release/pocketstation"
EVIDENCE="${ROOT}/target/evidence/remote"
rm -rf "${EVIDENCE}"
mkdir -p "${EVIDENCE}"
TARGET="phone@127.0.0.1:1"
MISSING_HOSTS="${EVIDENCE}/does-not-exist-known-hosts"
PIN="SHA256:AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"

if [[ ! -x "${BIN}" ]]; then
    echo "missing ${BIN}; run: cargo build --release" >&2
    exit 1
fi

echo "== unauthenticated remote probe is refused =="
set +e
"${BIN}" remote --ssh "${TARGET}" --known-hosts "${MISSING_HOSTS}" \
    > "${EVIDENCE}/no-pin.stdout" 2> "${EVIDENCE}/no-pin.stderr"
status=$?
set -e
if [[ "${status}" -ne 2 ]]; then
    echo "missing pin exited ${status}, expected a usage refusal (2)" >&2
    cat "${EVIDENCE}/no-pin.stderr" >&2
    exit 1
fi
grep -qi "refusing an unauthenticated remote probe" "${EVIDENCE}/no-pin.stderr"
echo "missing --ssh-host-key: PASS (exit ${status})"

echo "== malformed pin is refused =="
set +e
"${BIN}" remote --ssh "${TARGET}" --ssh-host-key "MD5:abcd" \
    --known-hosts "${MISSING_HOSTS}" \
    > "${EVIDENCE}/bad-pin.stdout" 2> "${EVIDENCE}/bad-pin.stderr"
status=$?
set -e
if [[ "${status}" -ne 2 ]]; then
    echo "malformed pin exited ${status}, expected 2" >&2
    cat "${EVIDENCE}/bad-pin.stderr" >&2
    exit 1
fi
echo "malformed fingerprint: PASS (exit ${status})"

echo "== missing trusted known_hosts is refused before SSH starts =="
set +e
"${BIN}" remote --ssh "${TARGET}" --ssh-host-key "${PIN}" \
    --known-hosts "${MISSING_HOSTS}" \
    > "${EVIDENCE}/no-hosts.stdout" 2> "${EVIDENCE}/no-hosts.stderr"
status=$?
set -e
if [[ "${status}" -eq 0 ]]; then
    echo "probe without known_hosts succeeded" >&2
    exit 1
fi
grep -Eqi "known_hosts|host key" "${EVIDENCE}/no-hosts.stderr" || {
    echo "missing known_hosts left no host-key diagnostic" >&2
    cat "${EVIDENCE}/no-hosts.stderr" >&2
    exit 1
}
echo "missing known_hosts: PASS (exit ${status})"

echo "remote probe: PASS (authentication gate refuses unpinned, malformed and untrusted probes)"
echo "remote probe success path: NOT RUN (no sshd and no phone on this host)"
