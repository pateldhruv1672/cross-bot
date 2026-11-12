#!/bin/bash
cd ~/Dhruv/wt/arch-generalized-core
mkdir -p runs/arch
avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
echo "MemAvailable ${avail} GB" > runs/arch/llm_runs.log
if [ "$avail" -lt 6 ]; then echo "not enough memory" >> runs/arch/llm_runs.log; exit 1; fi
export PYTHONUNBUFFERED=1
systemd-run --user --scope -p MemoryMax=6G -q env -u PYTHONPATH $HOME/Dhruv/xarm_bimanual/.venv_crossbot/bin/python tools/arch/run_symbolic.py --env-pack coffee_lab --goal "A guest at the tables wants a coffee: find guest_1 and bring them a coffee on the tray" --planner llm --agents llm --out runs/arch/coffee_lab_llm.json >> runs/arch/llm_runs.log 2>&1
echo "=== datacenter" >> runs/arch/llm_runs.log
systemd-run --user --scope -p MemoryMax=6G -q env -u PYTHONPATH $HOME/Dhruv/xarm_bimanual/.venv_crossbot/bin/python tools/arch/run_symbolic.py --env-pack datacenter --goal "One of the servers in the data hall is showing a fault. Find it, replace its failed memory module with a spare at the repair bench and put it back." --planner llm --agents llm --out runs/arch/datacenter_llm.json >> runs/arch/llm_runs.log 2>&1
echo "=== onboarding" >> runs/arch/llm_runs.log
systemd-run --user --scope -p MemoryMax=6G -q env -u PYTHONPATH $HOME/Dhruv/xarm_bimanual/.venv_crossbot/bin/python tools/arch/run_symbolic.py --env-pack datacenter --goal "One of the servers in the data hall is showing a fault. Find it, replace its failed memory module with a spare at the repair bench and put it back." --planner llm --onboard h1 --onboard ur5e_cell=bench --exclude xarm7_bimanual --out runs/arch/datacenter_onboard_llm.json >> runs/arch/llm_runs.log 2>&1
echo DONE >> runs/arch/llm_runs.log
