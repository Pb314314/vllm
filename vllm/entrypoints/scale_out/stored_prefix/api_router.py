# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from http import HTTPStatus

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, field_validator

from vllm.entrypoints.serve.engine.protocol import ErrorResponse
from vllm.entrypoints.serve.exception_handling.error_response import (
    create_error_response,
)
from vllm.entrypoints.serve.utils.api_utils import validate_json_request

router = APIRouter()


class StoredPrefixRequest(BaseModel):
    block_hashes: list[str]
    """The engine's block hashes of the prompt without its last token, in hex,
    from the first block on."""

    @field_validator("block_hashes")
    @classmethod
    def validate_block_hashes(cls, v: list[str]) -> list[str]:
        sizes = {len(bytes.fromhex(h)) for h in v}
        if len(sizes) > 1 or 0 in sizes:
            raise ValueError("block_hashes must be hashes of one length")
        return v


class StoredPrefixResponse(BaseModel):
    num_blocks: int
    """How many of the hashed blocks the KV store can resume from."""
    hash_block_size: int
    """The tokens per hash of the engine. Hashes of another size match nothing."""


@router.post(
    "/inference/v1/stored_prefix",
    dependencies=[Depends(validate_json_request)],
    response_model=StoredPrefixResponse,
    responses={
        HTTPStatus.BAD_REQUEST.value: {"model": ErrorResponse},
        HTTPStatus.NOT_IMPLEMENTED.value: {"model": ErrorResponse},
        HTTPStatus.SERVICE_UNAVAILABLE.value: {"model": ErrorResponse},
    },
)
async def stored_prefix(request: StoredPrefixRequest, raw_request: Request):
    """How much of a prompt the KV store holds. A hint for routing: it keeps
    nothing from being evicted, and the engine looks the prompt up again."""
    client = raw_request.app.state.stored_prefix_client
    if client is None:
        raise NotImplementedError("No KV store with prefix snapshots is configured")
    answer = await client.ask(list(map(bytes.fromhex, request.block_hashes)))
    if answer is None:
        error = create_error_response(
            "What the KV store holds is not known now",
            "ServiceUnavailableError",
            HTTPStatus.SERVICE_UNAVAILABLE,
        )
        return JSONResponse(error.model_dump(), status_code=error.error.code)
    num_blocks, hash_block_size = answer
    return StoredPrefixResponse(num_blocks=num_blocks, hash_block_size=hash_block_size)
