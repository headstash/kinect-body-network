#!/bin/bash
# build.sh [man|woman ...]: makes the .blend, .glb and pictures again, on the processor.
set -e; W=$(cd "$(dirname "$0")" && pwd); B=${BLENDER:-blender}
export BLENDER_USER_RESOURCES=$W/profile; mkdir -p "$W/profile"
[ -d "$W/profile/extensions/user_default/mpfb" ] || "$B" --background --command extension install-file -r user_default -e "$W"/add-on-mpfb-*.zip
for n in ${@:-man woman}; do nice "$B" --background --python-exit-code 1 --python "$W/build.py" -- $n; done
