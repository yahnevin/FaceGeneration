
def get_dimensions(tensor_shape):
    return [d.value for d in tensor_shape]

def get_num_elements(tensor_shape):
    num_elements = None
    for i, side in enumerate(tensor_shape):
        num_elements = side.value if i == 0 else num_elements*side.value

    return num_elements

