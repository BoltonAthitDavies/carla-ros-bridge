# import carla

# try:
#     client = carla.Client('localhost', 2000)
#     world = client.get_world()
    
#     # Get the recommended spawn points
#     spawn_points = world.get_map().get_spawn_points()
    
#     if spawn_points:
#         p = spawn_points[0] # Just grab the very first safe point
#         print("\n--- GUARANTEED SAFE SPAWN POINT ---")
#         # print current map
#         print(f"Current map: {world.get_map().name}")
#         print(f"spawn_point_ego_vehicle:=\"{p.location.x:.2f},{p.location.y:.2f},{p.location.z + 1.0:.2f},{p.rotation.roll:.2f},{p.rotation.pitch:.2f},{p.rotation.yaw:.2f}\"")
#     else:
#         print("Warning: This map has no predefined spawn points!")

# except Exception as e:
#     print(f"Error connecting to CARLA: {e}")
import carla
from collections import Counter

client = carla.Client('localhost', 2000)
client.set_timeout(10.0)
world = client.get_world()

actors = world.get_actors()

# Show all unique type_ids present in the world (for diagnosis)
type_counts = Counter(a.type_id for a in actors)
print("=== All actor types in world ===")
for type_id, count in sorted(type_counts.items()):
    print(f"  {count:3d}x  {type_id}")

# Try to find vegetation by semantic tag (tag 9 = Vegetation)
trees = [a for a in actors if 9 in a.semantic_tags]
print(f"\nVegetation actors found via semantic tag: {len(trees)}")

# NOTE: Town10HD trees are Unreal Foliage (Instanced Static Meshes).
# They are NOT actors and cannot be removed via the Python API.
# You must remove them in Unreal Editor:
#   Content/Carla/Maps/Town10HD  -> Foliage tool -> erase tree meshes
