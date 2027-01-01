#!/bin/bash
source /opt/ros/humble/setup.bash
for s in /opt/msgs /opt/drivers /opt/navrl; do [ -f $s/local_setup.bash ] && source $s/local_setup.bash; done
exec "$@"
