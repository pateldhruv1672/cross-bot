# Third-party code and assets

- `assets/ufactory/`: UFactory xArm-7 and xArm gripper USD and URDF, taken from the NVIDIA Isaac Sim asset library (UFactory robot description). Their original licenses apply; do not redistribute publicly without checking them.
- `integrations/cloak/patches/`: changes on top of Cloak (https://github.com/Stanford-TML/cloak, MIT License, Copyright (c) 2026 Michael Piseno, Guy Tevet and C. Karen Liu, Stanford University). The patches include xArm-7 meshes from MuJoCo Menagerie (`ufactory_xarm7`), whose own license applies.
- `openpi_client` is copied at setup time from the Cloak/openpi repository, not stored here.
