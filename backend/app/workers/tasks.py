import asyncio
import json
from celery import Celery
from backend.app.core.config import settings
from backend.app.repositories.db import Session
from backend.app.models.entities import Job, Dataset
from llm.benchmark.runner import benchmark
from llm.evaluation.metrics import quality

celery = Celery("forge", broker=settings.redis_url, backend=settings.redis_url)
celery.conf.update(task_track_started=True, worker_prefetch_multiplier=1, task_time_limit=3600)


@celery.task(name="forge.execute")
def execute(job_id):
    with Session() as s:
        job = s.get(Job, job_id)
        if not job or job.status == "CANCELLED":
            return
        job.status = "RUNNING"
        s.commit()
        try:
            if job.kind == "training":
                from llm.training.train import train

                ds = s.get(Dataset, job.config["dataset_id"])
                if not ds or ds.owner != job.owner:
                    raise ValueError("Dataset not found")
                result = train(job.config, ds.path, job.id)
            elif job.kind == "benchmark":
                from llm.serving.engine import engine

                if not engine.loaded_id:
                    engine.load(settings.model_id, settings.model_revision)
                result = asyncio.run(benchmark(job.config))
            elif job.kind == "evaluation":
                pairs = job.config.get("pairs", [])
                if not pairs:
                    result = {"status": "SKIPPED", "reason": "Ground truth required"}
                else:
                    result = {
                        "status": "VERIFIED",
                        "metrics": [quality(p["prediction"], p["reference"]) for p in pairs],
                    }
            else:
                raise ValueError("Unknown job kind")
            s.refresh(job)
            if job.status != "CANCELLED":
                job.result = result
                job.status = result.get("status", "COMPLETED")
                job.progress = 100
        except Exception as exc:
            job.status = "FAILED"
            job.error = type(exc).__name__ + ": " + str(exc)[:300]
        s.commit()
        return json.dumps(job.result)
