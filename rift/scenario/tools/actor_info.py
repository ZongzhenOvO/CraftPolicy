

from nuplan_plugin.actor_state.state_representation import TimePoint
from nuplan_plugin.actor_state.tracked_objects_types import TrackedObjectType
from nuplan_plugin.actor_state.vehicle_parameters import VehicleParameters


CONSTRUCTION_STATICS = {'static.prop.trafficwarning', 'static.prop.constructioncone'}


def get_vehicle_info(vehicle):
    vehicle_attributes = vehicle.attributes
    number_of_wheels = vehicle_attributes.get('number_of_wheels', None)
    role_name = vehicle_attributes.get("role_name")
    emergency = role_name == "emergency" or role_name == "dynamic_door"
    dynamic_door = role_name == "dynamic_door"

    vehicle_extent = vehicle.bounding_box.extent

    # Calculate actual vehicle dimensions
    vehicle_length = vehicle_extent.x * 2.0  # Actual length
    vehicle_width = vehicle_extent.y * 2.0  # Actual width
    vehicle_height = vehicle_extent.z * 2.0  # Actual height

    # Adjust width for vehicles with dynamic doors
    door_expanding_factor = 2 if dynamic_door else 1.0

    # Reference dimensions
    reference_length = 4.049 + 1.127  # Total reference length (front + rear)
    reference_width = 2.297  # Reference width

    # Calculate average scaling ratio
    ratio = sum([
        vehicle_width / reference_width,
        vehicle_length / reference_length,
    ]) / 2.0

    vehicle_parameters = VehicleParameters(
        vehicle_name=vehicle.type_id,
        vehicle_type=vehicle_attributes.get('role_name', 'background'),
        width=reference_width * ratio * door_expanding_factor,
        front_length=4.049 * ratio,
        rear_length=1.127 * ratio,
        wheel_base=3.089 * ratio,
        cog_position_from_rear_axle=1.67 * ratio,
        height=vehicle_height,
        emergency=emergency,
    )
    if number_of_wheels == 2:
        vehicle_type = TrackedObjectType.BICYCLE
    else:
        vehicle_type = TrackedObjectType.VEHICLE

    return vehicle_parameters, vehicle_type


def get_walker_info(walker):
    walker_attributes = walker.attributes
    walker_extent = walker.bounding_box.extent

    # Calculate actual walker dimensions
    walker_length = walker_extent.x * 2.0  # Actual length
    walker_width = walker_extent.y * 2.0  # Actual width
    walker_height = walker_extent.z * 2.0  # Actual height

    expanding_factor = 2.0
    walker_length = walker_length * expanding_factor
    walker_width = walker_width * expanding_factor

    # Use safe non-zero defaults for wheel_base and cog to avoid
    # division-by-zero or unstable kinematics in downstream code.
    wheel_base_default = max(0.1, walker_length * 0.5)
    cog_default = walker_length / 2.0

    walker_parameters = VehicleParameters(
        vehicle_name=walker.type_id,
        vehicle_type=walker_attributes.get('role_name', 'background'),
        width=walker_width,
        front_length=walker_length / 2,
        rear_length=walker_length / 2,
        wheel_base=wheel_base_default,
        cog_position_from_rear_axle=cog_default,
        height=walker_height,
    )
    walker_type = TrackedObjectType.PEDESTRIAN

    return walker_parameters, walker_type


def get_static_info(static):
    static_attributes = static.attributes
    static_extent = static.bounding_box.extent

    emergency = static.type_id in CONSTRUCTION_STATICS

    # Calculate actual static object dimensions
    static_length = static_extent.x * 2.0  # Actual length
    static_width = static_extent.y * 2.0  # Actual width
    static_height = static_extent.z * 2.0  # Actual height

    # Use safe non-zero defaults for static objects as well
    wheel_base_default = max(0.1, static_length * 0.5)
    cog_default = static_length / 2.0

    static_parameters = VehicleParameters(
        vehicle_name=static.type_id,
        vehicle_type=static_attributes.get('role_name', 'background'),
        width=static_width,
        front_length=static_length / 2,
        rear_length=static_length / 2,
        wheel_base=wheel_base_default,
        cog_position_from_rear_axle=cog_default,
        height=static_height,
        emergency=emergency,
    )
    static_type = TrackedObjectType.GENERIC_OBJECT

    return static_parameters, static_type
