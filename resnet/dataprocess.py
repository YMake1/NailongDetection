import os
from PIL import Image

from resnet.logger import set_logger

IMG_NO_PNG = ['.jpg', '.jpeg', '.bmp', '.gif', '.tiff', '.webp', '.ico']
DATA_ROOT = './data'

logger = set_logger('./logs/logs/dataprocess.log')

def img2png(input_file: str, output_file: str):
    try:
        _, ext = os.path.splitext(input_file)
        if ext.lower() not in IMG_NO_PNG:
            logger.info(f"{input_file} is not a valid image file.")
            return
        elif os.path.exists(output_file):
            logger.info(f"{output_file} already exists.")
            return
        else:
            with Image.open(input_file) as img:
                img.save(output_file, 'PNG')
            # logger.info(f"Converted {input_file} to {output_file}.")
            return
    except Exception as e:
        logger.error(f"Error: {e} during converting {input_file} to {output_file}.")

def process_folder(folder_path: str, r=False):
    try:
        for root, _, files in os.walk(folder_path):
            logger.info(f"Processing folder: {root}")
            image_count = 0
            for file in files:
                file_path = os.path.join(root, file)
                _, ext = os.path.splitext(file)
                ext = ext.lower()
                if ext in IMG_NO_PNG:
                    output_file = os.path.splitext(file_path)[0] + '.png'
                    img2png(file_path, output_file)
                    image_count += 1
            if image_count > 0:
                logger.info(f"Processed {image_count} images in folder: {root}")
            if not r:
                break
    except Exception as e:
        logger.error(f"Error during processing folder: {e}")

def del_not_png(folder_path: str, r=False):
    try:
        for root, _, files in os.walk(folder_path):
            logger.info(f"Processing folder: {root}")
            image_count = 0
            for file in files:
                _, ext = os.path.splitext(file)
                ext = ext.lower()
                if ext != '.png':
                    file_path = os.path.join(root, file)
                    os.remove(file_path)
                    image_count += 1
                    logger.info(f"Deleted: {file_path}")
            if image_count > 0:
                logger.info(f"Processed {image_count} images in folder: {root}")
            if not r:
                break
    except Exception as e:
        logger.error(f"Error during deleting files: {e}")

def check_image_integrity(image_dir: str, r=False):
    if r:
        for root, _, files in os.walk(image_dir):
            logger.info(f"Processing folder: {root}")
            for img_file in files:
                img_path = os.path.join(root, img_file)
                try:
                    with Image.open(img_path) as img:
                        img.verify()
                except (OSError, Image.DecompressionBombError) as e:
                    logger.error(f"Corrupted image: {img_path}, error: {e}")
                    os.remove(img_path)
    else:
        logger.info(f"Processing folder: {image_dir}")
        for img_file in os.listdir(image_dir):
            img_path = os.path.join(image_dir, img_file)
            if os.path.isfile(img_path):
                try:
                    with Image.open(img_path) as img:
                        img.verify()
                except (OSError, Image.DecompressionBombError) as e:
                    logger.error(f"Corrupted image: {img_path}, error: {e}")
            os.remove(img_path)

def reduce_size(image_dir: str, size=224, r=False):
    for root, _, files in os.walk(image_dir):
        logger.info(f"Processing folder: {root}")
        if not r and root != image_dir:
            continue
        for file in files:
            if file.endswith('.png'):
                file_path = os.path.join(root, file)
                try:
                    img: Image.Image = Image.open(file_path)
                    width, height = img.size
                    if width < size and height < size:
                        logger.info(f"Skipping image {file_path} because both dimensions are smaller than {size}.")
                        continue
                    if width < height:
                        new_width = size
                        new_height = int(height * size / width)
                    else:
                        new_height = size
                        new_width = int(width * size / height)
                    img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
                    img.save(file_path)
                    # logger.info(f"Resized image: {file_path}")
                except Exception as e:
                    logger.error(f"Error processing file {file_path}: {e}")
        if not r:
            break

if __name__ == '__main__':
    process_folder(f'{DATA_ROOT}/train', r=True)
    process_folder(f'{DATA_ROOT}/test', r=True)
    del_not_png(f'{DATA_ROOT}/train', r=True)
    del_not_png(f'{DATA_ROOT}/test', r=True)
    check_image_integrity(f'{DATA_ROOT}/train', r=True)
    check_image_integrity(f'{DATA_ROOT}/test', r=True)
    reduce_size(f'{DATA_ROOT}/train', size=224, r=True)
    reduce_size(f'{DATA_ROOT}/test', size=224, r=True)
    ...
