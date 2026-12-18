def matrix_dot_vector(a: list[list[int|float]], b: list[int|float]) -> list[int|float]:
    # Return a list where each element is the dot product of a row of 'a' with 'b'.
    # If the number of columns in 'a' does not match the length of 'b', return -1.
    import numpy as np
    a_arr = np.array(a)
    b_arr = np.array(b)
    
    # Проверяем, что 'a' — 2D-матрица и число её столбцов совпадает с длиной 'b'
    if a_arr.ndim != 2 or a_arr.shape[1] != b_arr.shape[0]:
        return -1
        
    return (a_arr @ b_arr).tolist()