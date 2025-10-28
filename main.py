"""
Main script to run the Next Level Education RAG Assistant
"""

import os
import sys
import logging
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
# Ensure we're loading from the project root directory
project_root = Path(__file__).parent
env_path = project_root / ".env"
load_dotenv(env_path)

# Handle SSL verification for development
import ssl
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Add src to path
sys.path.append(str(project_root / "src"))

from config.settings import settings
from src.workflows.chat_workflow import SessionManager

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def main():
    """Main function to run the RAG assistant"""
    logger.info("Starting Next Level Education RAG Assistant...")

    # Ensure we're working from the project root
    os.chdir(project_root)
    logger.info(f"Working directory: {os.getcwd()}")

    # Check environment variables
    if not settings.openai_api_key:
        logger.error("OPENAI_API_KEY environment variable is required")
        logger.error("Please create a .env file with your OpenAI API key")
        sys.exit(1)

    # Check data directory (relative to project root)
    data_dir = project_root / settings.data_dir
    if not data_dir.exists():
        logger.error(f"Data directory not found: {data_dir}")
        logger.error(f"Expected data directory at: {data_dir.absolute()}")
        sys.exit(1)

    logger.info(f"Data directory: {data_dir}")
    logger.info(f"OpenAI model: {settings.openai_model}")
    logger.info(f"Embedding model: {settings.openai_embedding_model}")

    try:
        # Initialize session manager
        logger.info("Initializing session manager...")
        session_manager = SessionManager()

        # Test the system
        logger.info("Testing the system...")
        test_response = session_manager.process_message(
            "Hello, what courses do you offer?"
        )
        logger.info(f"Test response: {test_response['response'][:100]}...")

        logger.info("System initialized successfully!")

        # Interactive mode
        print("\n" + "=" * 60)
        print("Next Level Education RAG Assistant")
        print("=" * 60)
        print("Type 'quit' to exit, 'stats' for system statistics")
        print("=" * 60)

        session_id = None

        while True:
            try:
                user_input = input("\nYou: ").strip()

                if user_input.lower() in ["quit", "exit", "q"]:
                    break
                elif user_input.lower() == "stats":
                    stats = session_manager.get_stats()
                    print(f"\nSystem Statistics:")
                    print(f"- Active Sessions: {stats['active_sessions']}")
                    print(f"- Total Messages: {stats['total_messages']}")
                    print(f"- Agent Model: {stats['agent_stats']['llm_model']}")
                    continue
                elif not user_input:
                    continue

                # Process message
                response = session_manager.process_message(user_input, session_id)
                session_id = response["session_id"]

                print(f"\nAssistant: {response['response']}")

            except KeyboardInterrupt:
                break
            except Exception as e:
                logger.error(f"Error in interactive mode: {e}")
                print(f"Error: {e}")

        print("\nGoodbye!")

    except Exception as e:
        logger.error(f"Failed to start application: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
