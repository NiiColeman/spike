import json
import time

from aiohttp import web

from .engine import Busy


@web.middleware
async def errors(request, handler):
    try:
        return await handler(request)
    except Busy as exc:
        return web.json_response({"error": str(exc)}, status=503, headers={"Retry-After": "1"})
    except ValueError as exc:
        return web.json_response({"error": str(exc)}, status=400)


async def payload(request):
    data = await request.json()
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")
    return data


def user_id(data, required=False):
    user = data.get("user", "")
    if not isinstance(user, str) or len(user) > 256 or (required and not user.strip()):
        raise ValueError("Invalid user identifier")
    return user


def inputs(data):
    unknown = data.keys() - {"messages", "model", "max_tokens", "temperature", "user", "stream", "stream_options"}
    if unknown:
        raise ValueError(f"Unsupported field(s): {', '.join(sorted(unknown))}")
    msgs, limit = data.get("messages"), data.get("max_tokens", 128)
    if not isinstance(msgs, list) or not msgs:
        raise ValueError("messages must be a nonempty array")
    for m in msgs:
        if (not isinstance(m, dict) or m.get("role") not in ("system", "assistant", "user")
                or not isinstance(m.get("content"), str)):
            raise ValueError("Each message needs a supported role and text content")
    if not any(m["role"] == "user" for m in msgs):
        raise ValueError("At least one user message is required")
    if type(limit) is not int or limit < 1:
        raise ValueError("max_tokens must be a positive integer")
    if data.get("temperature", 0) != 0:
        raise ValueError("Only greedy decoding (temperature=0) is supported")
    return msgs, limit


def application(service):
    app = web.Application(middlewares=[errors])

    async def lifespan(_):
        async with service.running():
            yield
    app.cleanup_ctx.append(lifespan)

    async def chat(request):
        data = await payload(request)
        msgs, limit = inputs(data)
        stream = data.get("stream", False)
        model = data.get("model", "auto")
        if type(stream) is not bool or not isinstance(model, str):
            raise ValueError("Invalid stream or model")
        options = data.get("stream_options", {})
        if (not isinstance(options, dict) or options.keys() - {"include_usage"}
                or type(options.get("include_usage", False)) is not bool or (options and not stream)):
            raise ValueError("Invalid stream_options")
        run = service.generate(msgs, user_id(data), limit, model)
        meta = {"id": run.id, "model": run.model, "created": int(time.time())}
        def usage():
            return {"prompt_tokens": len(run.job.prompt), "completion_tokens": run.count,
                    "total_tokens": len(run.job.prompt) + run.count}
        try:
            if not stream:
                text, reason = await run.collect()
                return web.json_response(dict(meta, object="chat.completion", usage=usage(), choices=[
                    {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": reason}]))
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream",
                                                   "Cache-Control": "no-cache"})
            await response.prepare(request)
            async for text, reason in run.pieces():
                chunk = dict(meta, object="chat.completion.chunk", choices=[
                    {"index": 0, "delta": {"content": text}, "finish_reason": reason}])
                await response.write(("data: " + json.dumps(chunk) + "\n\n").encode())
            if options.get("include_usage"):
                totals = dict(meta, object="chat.completion.chunk", choices=[], usage=usage())
                await response.write(("data: " + json.dumps(totals) + "\n\n").encode())
            await response.write(b"data: [DONE]\n\n")
            return response
        finally:
            run.job.cancelled = True

    async def compare(request):
        data = await payload(request)
        if data.keys() - {"messages", "max_tokens", "user", "temperature"}:
            raise ValueError("Comparison expects messages, user and optional max_tokens or temperature")
        msgs, limit = inputs(data)
        return web.json_response(await service.compare(msgs, user_id(data, required=True), limit))

    async def feedback(request):
        data = await payload(request)
        ident = data.get("comparison_id")
        if not isinstance(ident, str):
            raise ValueError("comparison_id is required")
        try:
            updated = service.router.feedback(ident, user_id(data, required=True), data.get("winner"))
        except KeyError:
            raise web.HTTPNotFound(text="Unknown comparison")
        return web.json_response({"updated": updated})

    async def metrics(request):
        return web.json_response({name: [{"queued": len(r.waiting), "active": len(r.active),
                                          "estimated_remaining_tokens": r.load,
                                          "healthy": r.failure is None, "forward_passes": r.steps,
                                          "processed_tokens": r.tokens, "peak_batch": r.peak_batch}
                                         for r in e.replicas] for name, e in service.experts.items()})

    async def models(request):
        return web.json_response({"object": "list", "data": [
            {"id": name, "object": "model", "owned_by": "local"} for name in service.experts]})

    app.router.add_post("/v1/chat/completions", chat)
    app.router.add_post("/v1/comparisons", compare)
    app.router.add_post("/v1/feedback", feedback)
    app.router.add_get("/metrics", metrics)
    app.router.add_get("/v1/models", models)
    return app
