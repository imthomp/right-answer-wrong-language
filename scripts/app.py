"""Optional local FastAPI wrapper for a QLoRA-adapted QA model."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

LOGGER = logging.getLogger(__name__)


class QueryRequest(BaseModel):
    context: str = Field(min_length=1, max_length=100_000)
    question: str = Field(min_length=1, max_length=4_000)


class ModelService:
    """Owns heavyweight model state without loading it at module import."""

    def __init__(self, base_model_id: str, adapter_path: str):
        self.base_model_id = base_model_id
        self.adapter_path = adapter_path
        self.model = None
        self.tokenizer = None

    @property
    def ready(self) -> bool:
        return self.model is not None and self.tokenizer is not None

    def load(self) -> None:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        quantization = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )
        base_model = AutoModelForCausalLM.from_pretrained(
            self.base_model_id,
            quantization_config=quantization,
            device_map="auto",
            trust_remote_code=True,
            local_files_only=True,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.base_model_id, local_files_only=True
        )
        self.model = PeftModel.from_pretrained(base_model, self.adapter_path)
        self.model.eval()

    def generate(self, context: str, question: str) -> str:
        if not self.ready:
            raise RuntimeError("model is not ready")
        import torch

        prompt = f"Context: {context}\n\nQuestion: {question}\nAnswer:"
        inputs = self.tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=8192
        ).to(self.model.device)
        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=50,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        new_tokens = outputs[0, inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def create_app(service: ModelService | None = None, *, load_on_startup: bool = True) -> FastAPI:
    service = service or ModelService(
        os.getenv("NIAH_BASE_MODEL", "meta-llama/Llama-3.1-8B"),
        os.getenv("NIAH_ADAPTER_PATH", "./models/llama3.1_finetuned_en"),
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if load_on_startup and not service.ready:
            service.load()
        yield

    application = FastAPI(title="Cross-Lingual Retrieval QA API", lifespan=lifespan)

    @application.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ready" if service.ready else "loading"}

    @application.post("/generate")
    def generate_answer(request: QueryRequest) -> dict[str, str]:
        if not service.ready:
            raise HTTPException(status_code=503, detail="model is not ready")
        try:
            return {"answer": service.generate(request.context, request.question)}
        except Exception as exc:
            LOGGER.exception("generation failed", exc_info=exc)
            raise HTTPException(status_code=500, detail="generation failed") from exc

    return application


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
