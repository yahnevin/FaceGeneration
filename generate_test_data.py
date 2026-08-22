from settings import *
from common_utils import *
import os
import matplotlib
#import matplotlib.image
import matplotlib.pyplot as pyplot
import numpy as np
#Python Imaging Library (Pillow - fork for PIL)
from PIL import Image
import cv2


def get_bounding_boxes_info():
    boxes_info = {}
    for s in read_all_lines(os.path.join(dataset_celeba_root, 'list_bbox_celeba.txt'))[2:]:
        s = s.lower()
        if '.jpg' not in s:
            continue
    
        tokens = [t for t in s.strip().replace('\t', ' ').split(' ') if len(t) > 0]
        image_name = tokens[0]
        values = [int(t) for t in tokens[1:]]        
        bounding_box = Object()
        bounding_box.column = values[0] - 1
        bounding_box.row = values[1] - 1
        
        bounding_box.width = values[2]
        bounding_box.height = values[3]
        
        boxes_info[image_name] = bounding_box
        
    return boxes_info


def get_training_image_names():
    lines = [s for s in [s.replace('\t', ' ').strip() for s in read_all_lines(os.path.join(dataset_celeba_root, 'list_eval_partition.txt'))]
             if len(s) > 0]

    #training_images = [s.split(' ')[0] for s in lines if s.endswith('0')]
    training_images = [s.split(' ')[0] for s in lines if True or s.endswith('0')]
    return training_images


#without reading full image
def get_image_size(path):
    image = Image.open(path, 'r');
    return image.width, image.height

def get_face_fragment_image_name(image_name):
    return image_name[:-4] + '_face_fragment.png'
    #return image_name[:-4] + '_face_fragment.jpg'


generated_root = os.path.join(dataset_celeba_root, 'generated')
source_face_fragments_dir = os.path.join(generated_root, 'face_fragments_source_extracted')
target_side = 512

def extract_face_fragments():
    face_boxes = get_bounding_boxes_info()
    image_names = get_training_image_names()
    #souce_images_dir = '/home/us/temp/shared_dir_win_7_64/temp/img_celeba.7z/img_celeba/'
    #souce_images_dir = os.path.join(dataset_celeba_root, 'img_celeba_source')
    souce_images_dir = os.path.join(dataset_celeba_root, 'img_celeba')
    souce_images_dir = '/run/media/us/FCE8147DE814387A/temp/img_celeba/'
    success_images = []
    max_sides = []
    for i, image_name in enumerate(image_names):
        if i % 1000 == 0:
            print(i)

        image_path = os.path.join(souce_images_dir, image_name)
        if not os.path.exists(image_path):
            continue

        bounding_box = face_boxes[image_name]
        center = [bounding_box.row, bounding_box.column] + np.array([bounding_box.height, bounding_box.width]) / 2.0
        max_side = max(bounding_box.width, bounding_box.height)
        if min(bounding_box.width, bounding_box.height) < 200:
            #continue
            pass

        image_width, image_height = get_image_size(image_path)
        #pyplot.imshow(image)
        #pyplot.show(block=True)
        left_top_corner = np.round(center - max_side/2.0)
        if not np.all(np.logical_and(0 <= left_top_corner, left_top_corner + max_side < [image_height, image_width])):
            print('Expected bigger size of area near to face for image {}'.format(image_name))
            print('star shrinking...')
            while not np.all(np.logical_and(0 <= left_top_corner, left_top_corner + max_side < [image_height, image_width])):
                left_top_corner += 1
                max_side -= 2

            trap = 10
            #continue

        face_fragments_dir = source_face_fragments_dir
        destination_path = os.path.join(face_fragments_dir, get_face_fragment_image_name(image_name))
        max_side_threshold = 1024
        next_side = min(max_side, max_side_threshold)
        if os.path.exists(destination_path) and get_image_size(destination_path) == (next_side, next_side):
            continue

        print('processing {}'.format(image_name))
        image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)

        with_face_fragment = image[int(left_top_corner[0]):int(left_top_corner[0] + max_side),
                                   int(left_top_corner[1]):int(left_top_corner[1] + max_side), :]

        if max_side > max_side_threshold:
            with_face_fragment = cv2.resize(with_face_fragment, (next_side, next_side), interpolation=cv2.INTER_AREA)

        ensure_directory(face_fragments_dir)
        #cv2.imwrite(destination_path, with_face_fragment, [int(cv2.IMWRITE_JPEG_QUALITY), 100])
        cv2.imwrite(destination_path, with_face_fragment, [int(cv2.IMWRITE_PNG_COMPRESSION), 9])
        #A = cv2.imread(destination_path, cv2.IMREAD_UNCHANGED)
        #if not np.all(A == with_face_fragment):
        #    raise Exception("expecte same")

        success_images.append(image_name)
        print('max side {} for {}'.format(max_side, image_name))
        max_sides.append(max_side)





def generate_zoom_levels():
    #face_boxes = get_bounding_boxes_info()
    #image_names = get_training_image_names()
    # souce_images_dir = '/home/us/temp/shared_dir_win_7_64/temp/img_celeba.7z/img_celeba/'
    #source_face_fragments_dir = os.path.join(dataset_celeba_root, 'img_celeba_source')
    #zoom_levels_root = os.path.join(generated_root, 'zoom_levels')
    faces_image_names = list(sorted(os.listdir(source_face_fragments_dir)))
    max_side = 512
    for name in faces_image_names:
        if not name.endswith('.png'):
            continue

        print(name)
        #os.path.join(zoom_levels_root, name)
        name_prefix = name[:name.index('_')]
        image = cv2.imread(os.path.join(source_face_fragments_dir, name), cv2.IMREAD_UNCHANGED)
        image_on_max_zoom = cv2.resize(image, (max_side, max_side),
            interpolation=(cv2.INTER_CUBIC if image.shape[0] <= max_side
                            else cv2.INTER_AREA)) if image.shape[0] != max_side else image


        assert(image_on_max_zoom.shape[0] == max_side)
        #continue
        #image_on_max_zoom[::2, :, :].shape

        #np.float128
        current_image = image_on_max_zoom.astype(np.double)
        current_side = max_side

        while current_side >= 4:
            zoom_dir = os.path.join(zoom_levels_root, '{}'.format(get_part_name_for_zoom_level(current_side)))
            ensure_directory(zoom_dir)

            destination_path = os.path.join(zoom_dir, '{}_{}.png'.format(name_prefix, get_part_name_for_zoom_level(current_side)))
            #if os.path.exists(destination_path):
            #    break

            #if current_side < 500 and not os.path.exists(destination_path):
            #if current_side < 2000 and not os.path.exists(destination_path):
            if current_side <= 64 and not os.path.exists(destination_path):
                cv2.imwrite(destination_path, np.round(current_image).clip(0, 255).astype(np.uint8), [int(cv2.IMWRITE_PNG_COMPRESSION), 9])

            current_image = current_image[::2, :, :] + current_image[1::2, :, :]
            current_image = (current_image[:, ::2, :] + current_image[:, 1::2, :])/4.0
            current_side >>= 1
            #image_on_max_zoom.astype(np.double)
            #get_zoom_level_part_name(max_side)
            #break

        #break
        #


        #pass

    """
    success_images = []
    max_sides = []
    for i, image_name in enumerate(image_names):
        if i % 1000 == 0:
            print(i)

        image_path = os.path.join(souce_images_dir, image_name)
        if not os.path.exists(image_path):
            continue

        bounding_box = face_boxes[image_name]
        center = [bounding_box.row, bounding_box.column] + np.array([bounding_box.height, bounding_box.width]) / 2.0
        max_side = max(bounding_box.width, bounding_box.height)
        if min(bounding_box.width, bounding_box.height) < 200:
            continue

        image_width, image_height = get_image_size(image_path)
        # pyplot.imshow(image)
        # pyplot.show(block=True)
        left_top_corner = np.round(center - max_side / 2.0)
        if not np.all(np.logical_and(0 <= left_top_corner, left_top_corner + max_side < [image_height, image_width])):
            print('Expected bigger size of area near to face for image {}'.format(image_name))
            continue

        face_fragments_dir = source_face_fragments_dir
        destination_path = os.path.join(face_fragments_dir, get_face_fragment_image_name(image_name))
        if os.path.exists(destination_path) and get_image_size(destination_path) == (max_side, max_side):
            continue

        print('processing {}'.format(image_name))
        image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)

        with_face_fragment = image[int(left_top_corner[0]):int(left_top_corner[0] + max_side),
                             int(left_top_corner[1]):int(left_top_corner[1] + max_side), :]

        ensure_directory(face_fragments_dir)
        cv2.imwrite(destination_path, with_face_fragment)

        success_images.append(image_name)
        print('max side {} for {}'.format(max_side, image_name))
        max_sides.append(max_side)
    """

#extract_face_fragments()
generate_zoom_levels()


