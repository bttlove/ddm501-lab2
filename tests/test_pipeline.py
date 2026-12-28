"""
Unit tests for ML Pipeline.

Run tests with:
    pytest tests/ -v
    pytest tests/ -v --cov=pipeline
"""

import pytest
from unittest.mock import MagicMock, patch


class TestDataIngestion:
    """Tests for data ingestion module."""
    
    def test_load_data_returns_dataset(self):
        """Test that load_data returns a dataset object."""
        from pipeline.data_ingestion import load_data
        
        data = load_data('ml-100k')
        assert data is not None
    
    def test_split_data_returns_train_test(self):
        """Test that split_data returns trainset and testset."""
        from pipeline.data_ingestion import load_data, split_data
        
        data = load_data('ml-100k')
        trainset, testset = split_data(data, test_size=0.2)
        
        assert trainset is not None
        assert testset is not None
        assert len(testset) > 0
    
    def test_get_data_stats(self):
        """Test that get_data_stats returns correct statistics."""
        from pipeline.data_ingestion import load_data, get_data_stats
        
        data = load_data('ml-100k')
        stats = get_data_stats(data)
        
        assert 'n_users' in stats
        assert 'n_items' in stats
        assert 'n_ratings' in stats
        assert stats['n_users'] > 0
        assert stats['n_items'] > 0


class TestPreprocessing:
    """Tests for preprocessing module."""
    
    def test_validate_trainset(self):
        """Test trainset validation."""
        from pipeline.data_ingestion import load_and_split
        from pipeline.preprocessing import validate_trainset
        
        trainset, _, _ = load_and_split()
        report = validate_trainset(trainset)
        
        assert 'is_valid' in report
        assert report['is_valid'] == True
    
    def test_get_rating_distribution(self):
        """Test rating distribution calculation."""
        from pipeline.data_ingestion import load_and_split
        from pipeline.preprocessing import get_rating_distribution
        
        trainset, _, _ = load_and_split()
        dist = get_rating_distribution(trainset)
        
        assert 'mean' in dist
        assert 'std' in dist
        assert 1.0 <= dist['mean'] <= 5.0


class TestTraining:
    """Tests for training module."""
    
    def test_list_available_models(self):
        """Test that available models are listed."""
        from pipeline.training import list_available_models
        
        models = list_available_models()
        assert 'svd' in models
        assert 'nmf' in models
        assert 'knn' in models
    
    def test_get_default_params(self):
        """Test getting default parameters."""
        from pipeline.training import get_default_params
        
        params = get_default_params('svd')
        assert 'n_factors' in params
        assert 'n_epochs' in params
    
    def test_train_evaluate_register(self):
        """Train, evaluate and register a tiny model end to end."""
        from pipeline.data_ingestion import load_and_split
        from pipeline.evaluation import evaluate_model
        from pipeline.registry import register_best_model
        from pipeline.training import setup_mlflow, train_model

        setup_mlflow()
        trainset, testset, _ = load_and_split()
        model, run_id = train_model(trainset, model_type="svd", n_factors=5, n_epochs=2)
        metrics = evaluate_model(model, testset, run_id)
        result = register_best_model()

        assert 0 < metrics["mae"] <= metrics["rmse"]
        assert result["run_id"] == run_id
        assert result["stage"] == "Production"

        import mlflow.pyfunc
        import pandas as pd

        loaded = mlflow.pyfunc.load_model(f"models:/{result['model_name']}/Production")
        rating = loaded.predict(pd.DataFrame({"user_id": ["196"], "movie_id": ["242"]}))
        assert 1.0 <= rating[0] <= 5.0

    def test_unknown_model_type(self):
        from pipeline.training import get_model_class

        with pytest.raises(ValueError):
            get_model_class("xgboost")


class TestEvaluation:
    """Tests for evaluation module."""
    
    def test_create_prediction_distribution_plot(self):
        """Test plot creation."""
        from pipeline.evaluation import create_prediction_distribution_plot
        from surprise import SVD, Dataset
        from surprise.model_selection import train_test_split
        
        # Quick training for test
        data = Dataset.load_builtin('ml-100k')
        trainset, testset = train_test_split(data, test_size=0.1)
        model = SVD(n_factors=10, n_epochs=5)
        model.fit(trainset)
        predictions = model.test(testset[:100])
        
        fig = create_prediction_distribution_plot(predictions)
        assert fig is not None


class TestRegistry:
    """Tests for registry module."""
    
    def test_list_registered_models(self):
        """Test listing registered models."""
        from pipeline.registry import list_registered_models
        
        # This should not raise an error
        models = list_registered_models()
        assert isinstance(models, list)


class TestConfig:
    """Tests for configuration."""
    
    def test_config_values(self):
        """Test that config has required values."""
        from pipeline.config import (
            DATASET_NAME,
            TEST_SIZE,
            DEFAULT_MODEL_TYPE,
            MODEL_CONFIGS,
        )
        
        assert DATASET_NAME == 'ml-100k'
        assert 0 < TEST_SIZE < 1
        assert DEFAULT_MODEL_TYPE in ['svd', 'nmf', 'knn']
        assert 'svd' in MODEL_CONFIGS


# =============================================================================
# Integration Tests
# =============================================================================
class TestPipelineIntegration:
    """Integration tests for the complete pipeline."""
    
    @pytest.mark.slow
    def test_full_pipeline(self):
        """Run every stage on a tiny model. Skip with: pytest -m "not slow"."""
        from pipeline.run_pipeline import run_pipeline

        results = run_pipeline(model_type="svd", n_factors=5, n_epochs=1)

        assert results["status"] == "completed"
        assert results["stages"]["training"]["run_id"]
        metrics = results["stages"]["evaluation"]["metrics"]
        assert 0 < metrics["mae"] <= metrics["rmse"] < 1.5

    def test_invalid_data_stops_before_training(self):
        """Data that fails validation must never reach training."""
        from pipeline.run_pipeline import run_pipeline

        with patch("pipeline.run_pipeline.setup_mlflow"), \
                patch("pipeline.run_pipeline.load_and_split",
                      return_value=(MagicMock(), [], {})), \
                patch("pipeline.run_pipeline.preprocess_data",
                      return_value={"preprocessing_successful": False}), \
                patch("pipeline.run_pipeline.train_model") as train:
            with pytest.raises(ValueError, match="Data validation failed"):
                run_pipeline()

        train.assert_not_called()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
