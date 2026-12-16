def distance(a, b):
    prod = 0
    i = 0
    while i != len(a):
        prod += (a[i] - b [i]) ** 2
        i += 1
    return prod ** 0.5
