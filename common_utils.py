import os


def ensure_directory(path_to_dir):
    if not os.path.exists(path_to_dir):
        os.makedirs(path_to_dir)


class Object(object):
    pass


def read_all_lines(file_path):
    with open(file_path, 'r') as f:
        return f.readlines()


def write_all_lines(file_path, lines):
    # if isinstance(lines, list):
    #    lines = '\n'.join(lines)

    with open(file_path, 'w') as f:
        if isinstance(lines, list):
            f.writelines(lines)
            return

        f.write(lines)