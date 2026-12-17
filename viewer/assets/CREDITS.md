# Viewer model credits

Converted to GLB by `python -m cavesim.subt_import` from the DARPA SubT models that Open Robotics
published on Gazebo Fuel (https://fuel.gazebosim.org/1.0/OpenRobotics/models/<name>).

| File | Fuel model | Licence |
|---|---|---|
| survivor.glb | Rescue Randy Sitting | CC0 1.0 |
| backpack.glb | JanSport Backpack Red | CC0 1.0 |
| phone.glb | Samsung J8 Black | CC0 1.0 |
| helmet.glb | Climbing Helmet With Light | CC BY 4.0, Open Robotics |
| rope.glb | Climbing Rope | CC BY 4.0, Open Robotics |
| base_station.glb | Base Station | CC0 1.0 |

The cave tiles and rock textures of the imported SubT maps (`maps/<world>/`) are by Open Robotics,
CC BY 4.0, from the same source.

The drone model, `drone_3d_model/drone.glb`, was made for this project by
`drone_3d_model/build_drone.py` (Blender) and is released under CC0 1.0. Without it drones are
drawn as spheres.

The Team 1 demo drone, `drone_3d_model/buster_drone.glb`, is "Buster Drone" by LaVADraGoN
(https://sketchfab.com/3d-models/buster-drone-294e79652f494130ad2ab00a13fdbafd), CC BY 4.0,
converted by `drone_3d_model/prep_buster.py` (flight pose baked, display stand removed, rescaled,
textures re-encoded). The viewer draws it by default; open the viewer with `?drone=quad` for the
original quad.
