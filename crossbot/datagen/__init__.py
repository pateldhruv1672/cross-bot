"""Simulated data generation for the bimanual xArm-7 coffee station (tasks, randomization, experts, QA, converters).

Pure-Python parts (config, randomize, objects, machine, success, qa, lerobot conversion) import without Isaac Sim or
cuRobo; the Isaac task layer lives in envs/tasks and the cuRobo planner service in crossbot/datagen/curobo_service.py
(runs in the isolated ~/Dhruv/envs/curobo environment).
"""
