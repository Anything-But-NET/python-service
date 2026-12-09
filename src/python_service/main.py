import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress

import uvicorn
from fastapi import FastAPI

from python_service.api.exception_handlers import install_generation_exception_handlers
from python_service.api.routes import router
from python_service.config import get_settings
from python_service.db.service import RagDbService
from python_service.kafka.consumer import IngestionKafkaWorker
from python_service.services.auth_client import CoreAuthClient
from python_service.services.evaluation_service import EvaluationService
from python_service.services.grounded_answer_service import GroundedAnswerService
from python_service.services.llm_client import OpenAICompatibleClient
from python_service.services.parse_service import MarkdownParserService
from python_service.services.query_rewriter_service import QueryRewriterService
from python_service.services.transform_service import VectorizationService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    logger.info("Initializing services...")

    parser_service = MarkdownParserService()
    vectorizer_service = VectorizationService(
        grpc_target=settings.vectorizer_grpc_target,
    )
    db_service = RagDbService(db_url=settings.db_url)
    await db_service.init_schema()

    llm_client = OpenAICompatibleClient(settings)
    rewriter_llm_client = OpenAICompatibleClient(
        settings,
        base_url=settings.rewriter_llm_base_url,
        api_key=(
            settings.rewriter_llm_api_key.get_secret_value()
            if settings.rewriter_llm_api_key is not None
            else None
        ),
        model=settings.rewriter_llm_model,
        timeout_seconds=settings.rewriter_llm_timeout_seconds,
        max_tokens=settings.rewriter_llm_max_tokens,
    )
    query_rewriter_service = QueryRewriterService(
        llm=rewriter_llm_client,
        settings=settings,
    )
    auth_client = CoreAuthClient(settings)
    app.state.settings = settings
    app.state.parser_service = parser_service
    app.state.vectorizer_service = vectorizer_service
    app.state.db_service = db_service
    app.state.llm_client = llm_client
    app.state.rewriter_llm_client = rewriter_llm_client
    app.state.query_rewriter_service = query_rewriter_service
    app.state.auth_client = auth_client
    app.state.grounded_answer_service = GroundedAnswerService(
        db=db_service,
        vectorizer=vectorizer_service,
        llm=llm_client,
        settings=settings,
        rewriter=query_rewriter_service,
    )
    app.state.evaluation_service = EvaluationService(
        db=db_service,
        grounded_answer_service=app.state.grounded_answer_service,
    )

    kafka_task: asyncio.Task[None] | None = None
    kafka_worker: IngestionKafkaWorker | None = None

    if settings.kafka_enabled:
        kafka_worker = IngestionKafkaWorker(
            parser=parser_service,
            vectorizer=vectorizer_service,
            db=db_service,
            kafka_brokers=settings.kafka_brokers,
            group_id=settings.kafka_group_id,
            topic=settings.kafka_topic,
        )
        kafka_task = asyncio.create_task(
            kafka_worker.start_consuming(),
            name="kafka-ingestion-worker",
        )

    app.state.kafka_worker = kafka_worker
    app.state.kafka_task = kafka_task

    try:
        yield
    finally:
        logger.info("Shutting down services...")
        if kafka_worker is not None:
            kafka_worker.stop()
        if kafka_task is not None:
            kafka_task.cancel()
            with suppress(asyncio.CancelledError):
                await kafka_task
        await auth_client.aclose()
        await rewriter_llm_client.aclose()
        await llm_client.aclose()
        vectorizer_service.close()
        await db_service.close()


def create_app() -> FastAPI:
    app = FastAPI(
        title="Python RAG Service",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.include_router(router)
    install_generation_exception_handlers(app)
    return app


app = create_app()


def main() -> None:
    settings = get_settings()
    print(settings.db_url)
    uvicorn.run(
        "python_service.main:app",
        host=settings.api_host,
        port=settings.api_port,
    )


if __name__ == "__main__":
    main()
