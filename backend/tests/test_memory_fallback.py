import os
import subprocess
import sys
from pathlib import Path


def test_blank_mongodb_uri_uses_shared_in_memory_reports():
    root = Path(__file__).resolve().parents[2]
    code = '''
import asyncio
from unittest.mock import patch

with patch('dotenv.load_dotenv'), patch('backend.services.mongodb.MongoClient') as client:
    import application
    from backend.services.mock_mongodb import MockMongoDBService
    from backend.services.report_generator import MarketResearchReportGenerator

    storage = application.mongodb
    assert isinstance(storage, MockMongoDBService)
    client.assert_not_called()
    generator = MarketResearchReportGenerator()
    report = asyncio.run(generator._generate_consumer_section_v2(
        {'job_id': 'test-job'}, {'consumer_insights': {}}
    ))
    assert storage.get_report('test-job', analysis_type='consumer_analysis_report')['report'] == report

    async def run_with_local_result(self, state):
        yield {'report': 'Final'}

    with patch.object(application.ThreeCAnalysisOrchestrator, 'run', run_with_local_result):
        asyncio.run(application.process_enhanced_3c_analysis('test-job', application.MarketResearchRequest()))
    assert application.job_status['test-job']['status'] == 'completed'
    assert storage.get_job('test-job')['status'] == 'completed'
    assert storage.get_report('test-job', analysis_type='3c_analysis')['report_data']['report'] == 'Final'
    client.assert_not_called()
'''
    env = {
        **os.environ,
        'MONGODB_URI': '',
        'OPENAI_API_KEY': 'test-openai-key',
        'TAVILY_API_KEY': 'test-tavily-key',
    }
    subprocess.run([sys.executable, '-c', code], cwd=root, env=env, check=True)
