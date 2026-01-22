"""
Improved pipeline runner with better error handling and progress tracking.
Runs the complete fitness tracker data processing and modeling pipeline.
"""

from pathlib import Path
import sys
import time
from typing import List, Tuple

# Add src directory to path
sys.path.append(str(Path(__file__).resolve().parents[0]))

from utils import setup_logger


logger = setup_logger(__name__)


class PipelineRunner:
    """Manages the execution of the complete ML pipeline."""
    
    def __init__(self):
        """Initialize the pipeline runner."""
        self.project_dir = Path(__file__).resolve().parents[1]
        self.src_dir = self.project_dir / "src"
        
        # Define pipeline stages
        self.pipeline_stages = [
            {
                'name': 'Data Processing',
                'script': self.src_dir / "data" / "make_dataset.py",
                'description': 'Load and process raw sensor data'
            },
            {
                'name': 'Outlier Removal',
                'script': self.src_dir / "features" / "remove_outliers.py",
                'description': 'Detect and remove outliers'
            },
            {
                'name': 'Feature Engineering',
                'script': self.src_dir / "features" / "build_features.py",
                'description': 'Create advanced features'
            },
            {
                'name': 'Model Training',
                'script': self.src_dir / "models" / "train_model.py",
                'description': 'Train and evaluate models'
            },
            {
                'name': 'Visualization',
                'script': self.src_dir / "visualization" / "visualize.py",
                'description': 'Generate visualizations'
            }
        ]
    
    def validate_scripts(self) -> Tuple[bool, List[str]]:
        """
        Validate that all pipeline scripts exist.
        
        Returns:
            Tuple of (all_exist: bool, missing_scripts: List[str])
        """
        missing_scripts = []
        
        for stage in self.pipeline_stages:
            if not stage['script'].exists():
                missing_scripts.append(str(stage['script']))
        
        return len(missing_scripts) == 0, missing_scripts
    
    def run_script(self, script_path: Path, stage_name: str, description: str) -> bool:
        """
        Run a single pipeline script.
        
        Args:
            script_path: Path to the script
            stage_name: Name of the pipeline stage
            description: Description of what the stage does
        
        Returns:
            True if successful, False otherwise
        """
        logger.info("=" * 60)
        logger.info(f"STAGE: {stage_name}")
        logger.info(f"Description: {description}")
        logger.info(f"Script: {script_path.name}")
        logger.info("=" * 60)
        
        start_time = time.time()
        
        try:
            # Import and run the script's main function
            import importlib.util
            
            spec = importlib.util.spec_from_file_location("module", script_path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            
            # Run the main function
            if hasattr(module, 'main'):
                module.main()
            else:
                logger.error(f"No 'main' function found in {script_path.name}")
                return False
            
            elapsed = time.time() - start_time
            logger.info(f"✓ {stage_name} completed in {elapsed:.2f} seconds")
            
            return True
            
        except Exception as e:
            elapsed = time.time() - start_time
            logger.error(f"✗ {stage_name} failed after {elapsed:.2f} seconds")
            logger.error(f"Error: {str(e)}", exc_info=True)
            return False
    
    def run_pipeline(self, skip_on_error: bool = False) -> bool:
        """
        Run the complete pipeline.
        
        Args:
            skip_on_error: If True, continue to next stage on error. If False, stop on first error.
        
        Returns:
            True if all stages succeeded, False otherwise
        """
        logger.info("\n" + "=" * 60)
        logger.info("FITNESS TRACKER PIPELINE")
        logger.info("=" * 60)
        logger.info(f"Project Directory: {self.project_dir}")
        logger.info(f"Total Stages: {len(self.pipeline_stages)}")
        logger.info("=" * 60 + "\n")
        
        # Validate all scripts exist
        all_exist, missing = self.validate_scripts()
        if not all_exist:
            logger.error("Missing scripts:")
            for script in missing:
                logger.error(f"  - {script}")
            logger.error("\nPlease ensure all pipeline scripts are present.")
            return False
        
        # Run each stage
        pipeline_start = time.time()
        failed_stages = []
        
        for i, stage in enumerate(self.pipeline_stages, 1):
            logger.info(f"\n>>> Stage {i}/{len(self.pipeline_stages)}")
            
            success = self.run_script(
                stage['script'],
                stage['name'],
                stage['description']
            )
            
            if not success:
                failed_stages.append(stage['name'])
                
                if not skip_on_error:
                    logger.error(f"\nPipeline stopped due to failure in: {stage['name']}")
                    return False
        
        # Pipeline summary
        total_elapsed = time.time() - pipeline_start
        
        logger.info("\n" + "=" * 60)
        logger.info("PIPELINE SUMMARY")
        logger.info("=" * 60)
        logger.info(f"Total time: {total_elapsed:.2f} seconds ({total_elapsed/60:.2f} minutes)")
        logger.info(f"Stages completed: {len(self.pipeline_stages) - len(failed_stages)}/{len(self.pipeline_stages)}")
        
        if failed_stages:
            logger.warning(f"Failed stages: {', '.join(failed_stages)}")
            logger.info("=" * 60 + "\n")
            return False
        else:
            logger.info("Status: ✓ ALL STAGES COMPLETED SUCCESSFULLY")
            logger.info("=" * 60 + "\n")
            return True


def main():
    """Main execution function."""
    try:
        runner = PipelineRunner()
        success = runner.run_pipeline(skip_on_error=False)
        
        if success:
            logger.info("Pipeline completed successfully!")
            logger.info("Check the following directories for outputs:")
            logger.info("  - data/interim/ for processed data")
            logger.info("  - models/ for trained models")
            logger.info("  - reports/figures/ for visualizations")
        else:
            logger.error("Pipeline failed. Check the logs above for details.")
            sys.exit(1)
            
    except KeyboardInterrupt:
        logger.warning("\nPipeline interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Pipeline failed with unexpected error: {str(e)}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
