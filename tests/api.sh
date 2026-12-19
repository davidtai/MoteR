#!/bin/sh
# mote's mega test 3 against moter: the tokenizer corpus and chat-template conformance cases, the endpoint end to
# end, then the agent. tests/api.py is mote's, unchanged, and has the endpoint's cases. Runs on a box with an
# NVIDIA GPU, never on a laptop.
#
#   tests/api.sh <model.gguf>
set -eu
cd "$(dirname "$0")/.."
model=$1
port=8794
ctx=16384

bazel build //moter
moter=bazel-bin/moter/moter
# The kernel sources are read at run time.
MOTE_KERNELS=$PWD/kernels
export MOTE_KERNELS
$moter selftest "$model" tests/fixtures/oracle.json
$moter "$model" --no-agent --port $port --ctx $ctx >/tmp/moter-api-test.log 2>&1 &
main=$!
# A second server without the MTP head, on the next port: what its drafts must not change.
$moter "$model" --no-agent --port $((port + 1)) --ctx $ctx --no-mtp >/tmp/moter-api-test-plain.log 2>&1 &
plain=$!
# `|| true`: in sh the trap's status is the script's, and the servers have ended by then on a pass.
trap "kill $main $plain 2>/dev/null || true" EXIT
curl -s --retry 120 --retry-delay 1 --retry-connrefused -o /dev/null "http://127.0.0.1:$port/health"
curl -s --retry 120 --retry-delay 1 --retry-connrefused -o /dev/null "http://127.0.0.1:$((port + 1))/health"
python3 -I tests/api.py $port $ctx /tmp/moter-api-test.log

# Both servers end, and give back the card's memory, before the agent loads its own engine: three don't fit.
kill $main $plain
wait $main $plain || true

# The agent: a task that takes each of its tools.
dir=$(mktemp -d)
echo "Write $dir/cubes.py that prints the squares of 1 to 5, one a line, and run it. Then make it print their cubes with the edit tool, run it again, and read the file back." |
    $moter "$model" --ctx $ctx >"$dir/out" 2>"$dir/err"
got=$(python3 -I "$dir/cubes.py" | tr '\n' ' ')
# A call the turn opens with follows the prompt mark on its line.
for tool in write bash edit read; do grep -Eq "^(> )?$tool " "$dir/out" || got="no $tool call"; done
[ "$got" = "1 8 27 64 125 " ] && echo "ok   the agent writes, runs, edits and reads a file" || { echo "FAIL the agent: $got ($dir)"; exit 1; }
