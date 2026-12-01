
def structure_function(s):
    """
    This function describes the structure of a multi-component system

    Args:
        s: component failure status vector,
         s[i] = 0 -> component[i] is failed at inspection time,
         s[i] = 1 -> component[i] is functioning at inspection time
    Returns: system faliure indicator
    """
    sub_1 = 1 - (1 - s[0]) * (1 - s[1])
    # sub_2 = 1 - (1 - s[2]) * (1 - s[3]) * (1 - s[4])
    sub_2 = s[2] * s[3] * s[4]

    return sub_1 * sub_2 

