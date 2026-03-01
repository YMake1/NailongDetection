import logging

def set_logger(log_file):
    logger = logging.getLogger(log_file)
    if not logger.hasHandlers():
        log_format = '%(asctime)s - %(levelname)s - %(message)s'
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(logging.Formatter(log_format))
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(logging.Formatter(log_format))
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
        logger.setLevel(logging.INFO)
    return logger
