import os
os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["FLAGS_enable_pir_in_executor"] = "0"
os.environ["FLAGS_enable_new_ir_in_executor"] = "0"
os.environ["FLAGS_new_executor_static_build"] = "0"
from loguru import logger
from service.pipelineService import pipelineService
import sys
import yaml

def main():
    if not os.path.exists("logs"):
        os.makedirs("logs")
    logger.add("logs/pipeline_{time}.log", rotation="10 MB", level="DEBUG")
    
    config_path = "config.yml"
    apiKey = None
    folderId = None

    if os.path.exists(config_path):
        try:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
                apiKey = config.get('yandex', {}).get('api_key')
                folderId = config.get('yandex', {}).get('folder_id')
                logger.info(f"Loaded credentials from {config_path}")
        except Exception as e:
            logger.error(f"Error reading {config_path}: {e}")

    if not apiKey:
        apiKey = os.getenv("YANDEX_API_KEY")
    if not folderId:
        folderId = os.getenv("YANDEX_FOLDER_ID")
    
    if not apiKey or not folderId:
        logger.error("Yandex API credentials not found in config.yml or environment variables")
        print("Please configure your credentials in config.yml (or YANDEX_API_KEY / YANDEX_FOLDER_ID environment variables).")
        sys.exit(1)

    pipeline = pipelineService(apiKey=apiKey, folderId=folderId)
    
    if len(sys.argv) < 2:
        logger.warning("No input image path provided via CLI. Looking for test_doc.jpg")
        imagePath = "test_doc.jpg"
    else:
        imagePath = sys.argv[1]

    if not os.path.exists(imagePath):
        logger.error(f"Input file does not exist: {imagePath}")
        print(f"Usage: python main.py <path_to_image>")
        sys.exit(1)

    try:
        result = pipeline.runPipeline(imagePath)
        print(f"Success! Document saved at: {result}")
    except Exception as e:
        logger.exception("An error occurred during execution.")
        print(f"Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
