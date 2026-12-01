
def structure_function(s):
    """
    This function describes the structure of a multi-component system

    Args:
        s: component failure status vector,
         s[i] = 0 -> component[i] is failed at inspection time,
         s[i] = 1 -> component[i] is functioning at inspection time
    Returns: system faliure indicator
    """
    # Large-scale 10-component example:
    # - Module A uses components 0..4
    # - Module B uses components 5..9
    # Each module has a parallel front stage and a series back stage.
    module_a_front = 1 - (1 - s[0]) * (1 - s[1])
    module_a_back = s[2] * s[3] * s[4]
    module_a = module_a_front * module_a_back

    module_b_front = 1 - (1 - s[5]) * (1 - s[6])
    module_b_back = s[7] * s[8] * s[9]
    module_b = module_b_front * module_b_back

    # The full system is series-connected across the two modules.
    return module_a * module_b


