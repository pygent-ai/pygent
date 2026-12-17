from __future__ import annotations

import pytest

from pygent.llm import (
    CapabilityPresetCatalog,
    ModelCapabilityCatalog,
    ProviderCatalog,
)
from tests.live.az_conformance.schemas import RouteKind, load_manifest

ALIYUN_TEXT_MODELS = {
    "qwen4-max",
    "qwen3.8-max",
    "qwen3.8-flash",
    "qwen3.7-max",
    "qwen3.7-plus",
    "qwen3.6-flash",
    "deepseek-v4.1-flash-1214",
    "deepseek-v4.1-flash-1017",
    "deepseek-v4.1-flash",
    "deepseek-v4-pro",
    "deepseek-v4-pro-0813",
    "deepseek-v4-flash-0731",
    "glm-5.4",
    "glm-5.2",
}

ALIYUN_SPECIALIZED_MODELS = {
    "qwen-image-3.0-pro",
    "wan2.7-image",
    "wan2.7-image-pro",
    "wan3.0-video",
    "happyhorse-1.1-i2v",
    "happyhorse-1.1-t2v",
    "happyhorse-1.1-r2v",
    "happywan",
    "decision-model",
    "qwen-audio-3.0-tts-plus",
    "qwen-audio-3.0-realtime-plus",
    "qwen-audio-3.0-asr-flash",
}

OFFICIAL_ROUTE_PROTOCOLS = {
    "openai": {
        "openai_chat_completions",
        "openai_audio_speech",
        "openai_embeddings",
        "openai_images",
        "openai_realtime",
    },
    "anthropic": {"anthropic_messages"},
    "google": {"gemini_generate_content"},
    "alibaba_cloud": {"openai_chat_completions"},
    "deepseek": {"openai_chat_completions", "anthropic_messages"},
    "zhipu": {"openai_chat_completions", "anthropic_messages"},
    "moonshot": {"openai_chat_completions", "anthropic_messages"},
    "minimax": {"openai_chat_completions", "anthropic_messages"},
    "volcengine": {"openai_chat_completions"},
    "xai": {"openai_chat_completions"},
}


def _complete_capability_mapping(
    *,
    input_modalities: tuple[str, ...],
    output_modalities: tuple[str, ...],
    streaming_output: tuple[str, ...],
    tools: bool,
    json_object: bool,
    json_schema: bool,
    reasoning: bool,
    context_tokens: int | None,
    max_output_tokens: int | None,
) -> dict[str, object]:
    return {
        "modalities": {
            "input": list(input_modalities),
            "output": list(output_modalities),
        },
        "streaming": {"output": list(streaming_output)},
        "tools": {
            "call": tools,
            "choice": ["none", "auto", "required", "named"] if tools else [],
            "parallel": tools,
        },
        "structured_output": {
            "json_object": json_object,
            "json_schema": json_schema,
        },
        "reasoning": {"supported": reasoning, "controllable": reasoning},
        "limits": {
            "context_tokens": context_tokens,
            "max_output_tokens": max_output_tokens,
        },
    }


def test_builtin_provider_catalog_projects_protocol_specific_connections() -> None:
    catalog = ProviderCatalog.builtin()

    assert tuple(catalog.providers) == (
        "deepseek",
        "anthropic",
        "openai",
        "google",
        "alibaba_cloud",
        "zhipu",
        "moonshot",
        "minimax",
        "volcengine",
        "xai",
        "aliyun_token_plan",
    )
    deepseek = catalog.providers["deepseek"]
    assert deepseek.display_name == "DeepSeek"
    assert deepseek.default_protocol == "openai_chat_completions"
    openai = deepseek.protocols["openai_chat_completions"]
    assert openai.protocol == "openai_chat_completions"
    assert openai.base_url == "https://api.deepseek.com"
    assert openai.authentication == "bearer"
    assert openai.api_key_env == "DEEPSEEK_API_KEY"
    assert "thinking" in openai.provider_options_schema["properties"]
    anthropic_wire = deepseek.protocols["anthropic_messages"]
    assert anthropic_wire.base_url == "https://api.deepseek.com/anthropic"
    assert anthropic_wire.api_key_env == "DEEPSEEK_API_KEY"
    assert set(anthropic_wire.provider_options_schema["properties"]) == {
        "thinking",
        "output_config",
        "service_tier",
        "stop_sequences",
    }
    anthropic = catalog.providers["anthropic"]
    assert anthropic.default_protocol == "anthropic_messages"
    assert (
        anthropic.protocols["anthropic_messages"].base_url
        == "https://api.anthropic.com"
    )
    assert anthropic.protocols["anthropic_messages"].api_key_env == "ANTHROPIC_API_KEY"
    assert (
        anthropic.protocols["anthropic_messages"].provider_options_schema
        == anthropic_wire.provider_options_schema
    )


def test_builtin_provider_catalog_has_official_multi_provider_connections() -> None:
    catalog = ProviderCatalog.builtin()

    expected = {
        "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
        "google": (
            "https://generativelanguage.googleapis.com/v1beta",
            "GEMINI_API_KEY",
        ),
        "alibaba_cloud": (
            "https://dashscope.aliyuncs.com/compatible-mode/v1",
            "DASHSCOPE_API_KEY",
        ),
        "zhipu": ("https://open.bigmodel.cn/api/paas/v4", "ZHIPU_API_KEY"),
        "moonshot": ("https://api.moonshot.cn/v1", "MOONSHOT_API_KEY"),
        "minimax": ("https://api.minimax.io/v1", "MINIMAX_API_KEY"),
        "volcengine": (
            "https://ark.cn-beijing.volces.com/api/v3",
            "ARK_API_KEY",
        ),
        "xai": ("https://api.x.ai/v1", "XAI_API_KEY"),
    }
    for provider, (base_url, api_key_env) in expected.items():
        preset = catalog.providers[provider]
        protocol = preset.protocols[preset.default_protocol]
        assert protocol.base_url == base_url
        assert protocol.api_key_env == api_key_env

    assert catalog.providers["openai"].protocols["openai_responses"].base_url == (
        "https://api.openai.com/v1"
    )
    assert catalog.providers["moonshot"].protocols["anthropic_messages"].base_url == (
        "https://api.moonshot.cn/anthropic"
    )
    assert catalog.providers["zhipu"].protocols["anthropic_messages"].base_url == (
        "https://open.bigmodel.cn/api/anthropic"
    )
    assert catalog.providers["minimax"].protocols["anthropic_messages"].base_url == (
        "https://api.minimax.io/anthropic"
    )
    assert catalog.providers["volcengine"].protocols[
        "ark_video_generation"
    ].base_url == ("https://ark.cn-beijing.volces.com/api/v3")


def test_builtin_catalog_projects_every_official_manifest_model() -> None:
    manifest = load_manifest()
    expected = {
        (
            route.canonical_provider,
            route.canonical_model_id,
            requirements.protocol,
        )
        for route in manifest.routes
        if route.catalog_eligible
        and route.canonical_provider in OFFICIAL_ROUTE_PROTOCOLS
        for requirements in route.protocols
        if requirements.protocol in OFFICIAL_ROUTE_PROTOCOLS[route.canonical_provider]
    }
    actual = {
        key
        for key in ModelCapabilityCatalog.builtin().models
        if key[0] in OFFICIAL_ROUTE_PROTOCOLS
        and key[2] in OFFICIAL_ROUTE_PROTOCOLS[key[0]]
    }

    assert actual == expected


def test_az_gateway_aliases_never_enter_builtin_catalog() -> None:
    manifest = load_manifest()
    forbidden = {
        route.route_id
        for route in manifest.routes
        if route.kind is not RouteKind.OFFICIAL_MODEL
    }

    assert forbidden.isdisjoint(
        model_id for _, model_id, _ in ModelCapabilityCatalog.builtin().models
    )


def test_builtin_openai_gpt5_and_reasoning_models_match_official_modalities() -> None:
    catalog = ModelCapabilityCatalog.builtin()
    model_ids = {
        "gpt-5",
        "gpt-5-chat-latest",
        "gpt-5-mini",
        "gpt-5-nano",
        "gpt-5.1",
        "gpt-5.2",
        "gpt-5.4",
        "gpt-5.4-mini",
        "gpt-5.4-nano",
        "gpt-5.5",
        "gpt-5.6-luna",
        "gpt-5.6-sol",
        "gpt-5.6-terra",
        "gpt-6-astra",
        "o3",
        "o4-mini",
    }

    for model_id in model_ids:
        for protocol in ("openai_chat_completions", "openai_responses"):
            capabilities = catalog.models[("openai", model_id, protocol)]
            assert "image" in capabilities.modalities.input

    for protocol in ("openai_chat_completions", "openai_responses"):
        chat = catalog.models[("openai", "gpt-5-chat-latest", protocol)]
        assert not chat.reasoning.supported
        assert chat.limits.context_tokens == 128_000
        assert chat.limits.max_output_tokens == 16_384


def test_builtin_openai_specialized_models_use_their_actual_wire_protocols() -> None:
    catalog = ModelCapabilityCatalog.builtin()

    assert {
        protocol
        for provider, model_id, protocol in catalog.models
        if provider == "openai" and model_id.startswith("gpt-image-")
    } == {"openai_images"}
    assert {
        protocol
        for provider, model_id, protocol in catalog.models
        if provider == "openai" and model_id.startswith("gpt-realtime")
    } == {"openai_realtime"}
    assert {
        protocol
        for provider, model_id, protocol in catalog.models
        if provider == "openai" and model_id.startswith("text-embedding-")
    } == {"openai_embeddings"}
    assert {
        protocol
        for provider, model_id, protocol in catalog.models
        if provider == "openai" and model_id == "gpt-4o-mini-tts"
    } == {"openai_audio_speech"}
    assert (
        "openai",
        "gpt-audio",
        "openai_responses",
    ) not in catalog.models


def test_builtin_openai_audio_and_realtime_capabilities_match_official_models() -> None:
    catalog = ModelCapabilityCatalog.builtin()

    for model_id in ("gpt-audio", "gpt-audio-1.5"):
        audio = catalog.models[("openai", model_id, "openai_chat_completions")]
        assert audio.modalities.input == ("text", "audio")
        assert audio.modalities.output == ("text", "audio")
        assert audio.tools.call
        assert not audio.structured_output.json_object
        assert not audio.structured_output.json_schema
        assert not audio.reasoning.supported
        assert audio.limits.context_tokens == 128_000
        assert audio.limits.max_output_tokens == 16_384

    realtime = catalog.models[("openai", "gpt-realtime", "openai_realtime")]
    realtime2 = catalog.models[("openai", "gpt-realtime-2", "openai_realtime")]
    for capabilities in (realtime, realtime2):
        assert capabilities.modalities.input == ("text", "image", "audio")
        assert capabilities.modalities.output == ("text", "audio")
        assert capabilities.streaming.output == ("text", "audio")
        assert capabilities.tools.call
        assert not capabilities.structured_output.json_object
        assert not capabilities.structured_output.json_schema
    assert not realtime.reasoning.supported
    assert not realtime.tools.parallel
    assert realtime.limits.context_tokens == 32_000
    assert realtime.limits.max_output_tokens == 4_096
    assert realtime2.reasoning.supported
    assert realtime2.reasoning.controllable
    assert realtime2.tools.parallel
    assert realtime2.limits.context_tokens == 128_000
    assert realtime2.limits.max_output_tokens == 32_000
    assert (
        "openai",
        "gpt-audio-1.5",
        "openai_responses",
    ) not in catalog.models


def test_builtin_chatgpt_4o_matches_its_restricted_official_feature_set() -> None:
    catalog = ModelCapabilityCatalog.builtin()

    for protocol in ("openai_chat_completions", "openai_responses"):
        capabilities = catalog.models[("openai", "chatgpt-4o-latest", protocol)]
        assert capabilities.modalities.input == ("text", "image")
        assert not capabilities.tools.call
        assert not capabilities.structured_output.json_object
        assert not capabilities.structured_output.json_schema
        assert capabilities.limits.context_tokens == 128_000
        assert capabilities.limits.max_output_tokens == 16_384


@pytest.mark.parametrize(
    ("model_id", "context_tokens", "max_output_tokens"),
    [
        ("gpt-4.1", 1_047_576, 32_768),
        ("gpt-4.1-2025-04-14", 1_047_576, 32_768),
        ("gpt-4.1-mini", 1_047_576, 32_768),
        ("gpt-4o", 128_000, 16_384),
        ("gpt-4o-2024-05-13", 128_000, 16_384),
        ("gpt-4o-2024-08-06", 128_000, 16_384),
        ("gpt-4o-2024-11-20", 128_000, 16_384),
        ("gpt-4o-mini", 128_000, 16_384),
        ("gpt-4o-mini-2024-07-18", 128_000, 16_384),
        ("gpt-oss-120b", 131_072, 131_072),
    ],
)
@pytest.mark.parametrize("protocol", ["openai_chat_completions", "openai_responses"])
def test_builtin_openai_legacy_model_limits_match_official_models(
    model_id: str,
    context_tokens: int,
    max_output_tokens: int,
    protocol: str,
) -> None:
    capabilities = ModelCapabilityCatalog.builtin().models[
        ("openai", model_id, protocol)
    ]

    assert capabilities.limits.context_tokens == context_tokens
    assert capabilities.limits.max_output_tokens == max_output_tokens


def test_builtin_first_gpt_4o_snapshot_predates_json_schema_output() -> None:
    catalog = ModelCapabilityCatalog.builtin()

    for protocol in ("openai_chat_completions", "openai_responses"):
        capabilities = catalog.models[("openai", "gpt-4o-2024-05-13", protocol)]
        assert capabilities.structured_output.json_object
        assert not capabilities.structured_output.json_schema


def test_builtin_gpt_oss_does_not_claim_runtime_specific_tool_controls() -> None:
    catalog = ModelCapabilityCatalog.builtin()

    for protocol in ("openai_chat_completions", "openai_responses"):
        capabilities = catalog.models[("openai", "gpt-oss-120b", protocol)]
        assert capabilities.tools.call
        assert capabilities.tools.choice == ()
        assert not capabilities.tools.parallel


def test_builtin_token_plan_provider_has_two_executable_protocol_presets() -> None:
    preset = ProviderCatalog.builtin().providers["aliyun_token_plan"]

    assert preset.display_name == "Alibaba Cloud Token Plan"
    assert preset.default_protocol == "openai_chat_completions"
    assert set(preset.protocols) == {
        "openai_chat_completions",
        "anthropic_messages",
    }
    assert (
        preset.protocols["openai_chat_completions"].base_url
        == "https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
    )
    assert preset.protocols["openai_chat_completions"].api_key_env == (
        "ALIYUN_TOKEN_PLAN_OPENAI_API_KEY"
    )
    openai_schema = preset.protocols["openai_chat_completions"].provider_options_schema
    assert set(openai_schema["properties"]) == {
        "enable_thinking",
        "preserve_thinking",
        "reasoning_effort",
        "thinking",
        "thinking_budget",
        "tool_stream",
    }
    assert openai_schema["additionalProperties"] is False
    assert (
        preset.protocols["anthropic_messages"].base_url
        == "https://token-plan.cn-beijing.maas.aliyuncs.com/apps/anthropic"
    )
    assert preset.protocols["anthropic_messages"].api_key_env == (
        "ALIYUN_TOKEN_PLAN_ANTHROPIC_API_KEY"
    )


def test_builtin_token_plan_catalog_has_all_26_models_and_40_records() -> None:
    records = {
        key: value
        for key, value in ModelCapabilityCatalog.builtin().models.items()
        if key[0] == "aliyun_token_plan"
    }

    assert {key[1] for key in records} == (
        ALIYUN_TEXT_MODELS | ALIYUN_SPECIALIZED_MODELS
    )
    assert len(records) == 40
    for model_id in ALIYUN_TEXT_MODELS:
        assert (
            "aliyun_token_plan",
            model_id,
            "openai_chat_completions",
        ) in records
        assert ("aliyun_token_plan", model_id, "anthropic_messages") in records


@pytest.mark.parametrize(
    "model_id,input_modalities",
    [
        ("qwen4-max", ("text", "image")),
        ("qwen3.8-max", ("text", "image")),
        ("qwen3.8-flash", ("text", "image")),
        ("qwen3.7-max", ("text",)),
        ("qwen3.7-plus", ("text", "image")),
        ("qwen3.6-flash", ("text", "image")),
        ("deepseek-v4.1-flash-1214", ("text", "image")),
        ("deepseek-v4.1-flash-1017", ("text", "image")),
        ("deepseek-v4.1-flash", ("text", "image")),
        ("deepseek-v4-pro", ("text",)),
        ("deepseek-v4-pro-0813", ("text",)),
        ("deepseek-v4-flash-0731", ("text",)),
        ("glm-5.4", ("text", "image")),
        ("glm-5.2", ("text",)),
    ],
)
@pytest.mark.parametrize("protocol", ["openai_chat_completions", "anthropic_messages"])
def test_builtin_token_plan_text_capability_record_is_complete(
    model_id: str,
    input_modalities: tuple[str, ...],
    protocol: str,
) -> None:
    modern_qwen = model_id.startswith(("qwen3.7", "qwen3.8", "qwen4"))
    json_schema = (
        modern_qwen
        if protocol == "openai_chat_completions"
        else model_id != "qwen3.6-flash"
    )

    capabilities = ModelCapabilityCatalog.builtin().models[
        ("aliyun_token_plan", model_id, protocol)
    ]

    assert capabilities.to_mapping() == _complete_capability_mapping(
        input_modalities=input_modalities,
        output_modalities=("text",),
        streaming_output=("text",),
        tools=True,
        json_object=True,
        json_schema=json_schema,
        reasoning=True,
        context_tokens=1_000_000,
        max_output_tokens=None,
    )


@pytest.mark.parametrize(
    (
        "model_id",
        "protocol",
        "input_modalities",
        "output_modalities",
        "streaming_output",
        "tools",
        "context_tokens",
        "max_output_tokens",
    ),
    [
        (
            "qwen-image-3.0-pro",
            "dashscope_multimodal_generation",
            ("text", "image"),
            ("image",),
            (),
            False,
            None,
            None,
        ),
        (
            "wan2.7-image",
            "dashscope_multimodal_generation",
            ("text", "image"),
            ("image",),
            (),
            False,
            None,
            None,
        ),
        (
            "wan2.7-image-pro",
            "dashscope_multimodal_generation",
            ("text", "image"),
            ("image",),
            (),
            False,
            None,
            None,
        ),
        (
            "happyhorse-1.1-i2v",
            "dashscope_video_generation",
            ("text", "image"),
            ("video",),
            (),
            False,
            None,
            None,
        ),
        (
            "happyhorse-1.1-t2v",
            "dashscope_video_generation",
            ("text",),
            ("video",),
            (),
            False,
            None,
            None,
        ),
        (
            "happyhorse-1.1-r2v",
            "dashscope_video_generation",
            ("text", "image"),
            ("video",),
            (),
            False,
            None,
            None,
        ),
        (
            "qwen-audio-3.0-tts-plus",
            "dashscope_speech_synthesis",
            ("text",),
            ("audio",),
            ("audio",),
            False,
            None,
            None,
        ),
        (
            "qwen-audio-3.0-realtime-plus",
            "dashscope_realtime",
            ("text", "audio"),
            ("text", "audio"),
            ("text", "audio"),
            True,
            40_960,
            8_192,
        ),
        (
            "qwen-audio-3.0-asr-flash",
            "dashscope_speech_recognition",
            ("audio",),
            ("text",),
            (),
            False,
            None,
            None,
        ),
    ],
)
def test_builtin_token_plan_specialized_capability_record_is_complete(
    model_id: str,
    protocol: str,
    input_modalities: tuple[str, ...],
    output_modalities: tuple[str, ...],
    streaming_output: tuple[str, ...],
    tools: bool,
    context_tokens: int | None,
    max_output_tokens: int | None,
) -> None:
    capabilities = ModelCapabilityCatalog.builtin().models[
        ("aliyun_token_plan", model_id, protocol)
    ]

    assert capabilities.to_mapping() == _complete_capability_mapping(
        input_modalities=input_modalities,
        output_modalities=output_modalities,
        streaming_output=streaming_output,
        tools=tools,
        json_object=False,
        json_schema=False,
        reasoning=False,
        context_tokens=context_tokens,
        max_output_tokens=max_output_tokens,
    )


@pytest.mark.parametrize(
    (
        "model_id",
        "protocol",
        "input_modalities",
        "output_modalities",
    ),
    [
        (
            "doubao-seedance-2-0-260128",
            "ark_video_generation",
            ("text",),
            ("video",),
        ),
        (
            "doubao-seedance-2-5-260628",
            "ark_video_generation",
            ("text",),
            ("video",),
        ),
        (
            "doubao-seedance-2-5-flash-261115",
            "ark_video_generation",
            ("text",),
            ("video",),
        ),
        (
            "doubao-seedream-5-0-260128",
            "openai_images",
            ("text", "image"),
            ("image",),
        ),
        (
            "doubao-seedream-5-0-pro-260628",
            "openai_images",
            ("text", "image"),
            ("image",),
        ),
        (
            "doubao-seedream-5-5-261028",
            "openai_images",
            ("text", "image"),
            ("image",),
        ),
    ],
)
def test_builtin_volcengine_media_capability_record_is_complete(
    model_id: str,
    protocol: str,
    input_modalities: tuple[str, ...],
    output_modalities: tuple[str, ...],
) -> None:
    capabilities = ModelCapabilityCatalog.builtin().models[
        ("volcengine", model_id, protocol)
    ]

    assert capabilities.to_mapping() == _complete_capability_mapping(
        input_modalities=input_modalities,
        output_modalities=output_modalities,
        streaming_output=(),
        tools=False,
        json_object=False,
        json_schema=False,
        reasoning=False,
        context_tokens=None,
        max_output_tokens=None,
    )


def test_builtin_model_capabilities_use_provider_model_protocol_key() -> None:
    catalog = ModelCapabilityCatalog.builtin()

    expected = {
        ("deepseek", "deepseek-v4-flash", "openai_chat_completions"),
        ("deepseek", "deepseek-v4-pro", "openai_chat_completions"),
        ("deepseek", "deepseek-v4-flash", "anthropic_messages"),
        ("deepseek", "deepseek-v4-pro", "anthropic_messages"),
        ("anthropic", "claude-fable-5", "anthropic_messages"),
        ("anthropic", "claude-opus-5", "anthropic_messages"),
        ("anthropic", "claude-sonnet-5", "anthropic_messages"),
        ("anthropic", "claude-haiku-4-5-20251001", "anthropic_messages"),
    }
    expected.update(
        ("aliyun_token_plan", model_id, protocol)
        for model_id in ALIYUN_TEXT_MODELS
        for protocol in ("openai_chat_completions", "anthropic_messages")
    )
    specialized_protocols = {
        "qwen-image-3.0-pro": "dashscope_multimodal_generation",
        "wan2.7-image": "dashscope_multimodal_generation",
        "wan2.7-image-pro": "dashscope_multimodal_generation",
        "wan3.0-video": "dashscope_video_generation",
        "happyhorse-1.1-i2v": "dashscope_video_generation",
        "happyhorse-1.1-t2v": "dashscope_video_generation",
        "happyhorse-1.1-r2v": "dashscope_video_generation",
        "happywan": "dashscope_video_generation",
        "decision-model": "openai_chat_completions",
        "qwen-audio-3.0-tts-plus": "dashscope_speech_synthesis",
        "qwen-audio-3.0-realtime-plus": "dashscope_realtime",
        "qwen-audio-3.0-asr-flash": "dashscope_speech_recognition",
    }
    expected.update(
        ("aliyun_token_plan", model_id, protocol)
        for model_id, protocol in specialized_protocols.items()
    )
    assert expected <= set(catalog.models)
    capabilities = catalog.models[
        ("deepseek", "deepseek-v4-flash", "openai_chat_completions")
    ]
    assert capabilities.modalities.input == ("text",)
    assert capabilities.streaming.output == ("text",)
    assert capabilities.tools.call
    assert capabilities.structured_output.json_object
    assert not capabilities.structured_output.json_schema
    assert capabilities.reasoning.controllable
    assert capabilities.limits.context_tokens == 1_000_000
    assert capabilities.limits.max_output_tokens == 384_000


@pytest.mark.parametrize(
    "model_id, context_tokens, max_output_tokens",
    [
        ("claude-fable-5", 1_000_000, 128_000),
        ("claude-opus-5", 1_000_000, 128_000),
        ("claude-sonnet-5", 1_000_000, 128_000),
        ("claude-haiku-4-5-20251001", 200_000, 64_000),
    ],
)
def test_builtin_anthropic_capabilities_are_complete(
    model_id: str, context_tokens: int, max_output_tokens: int
) -> None:
    capabilities = ModelCapabilityCatalog.builtin().models[
        ("anthropic", model_id, "anthropic_messages")
    ]

    assert capabilities.modalities.input == ("text", "image")
    assert capabilities.modalities.output == ("text",)
    assert capabilities.streaming.output == ("text",)
    assert capabilities.tools.call
    assert capabilities.tools.choice == ("none", "auto", "required", "named")
    assert capabilities.tools.parallel
    assert capabilities.structured_output.json_object
    assert capabilities.structured_output.json_schema
    assert capabilities.reasoning.supported
    assert capabilities.reasoning.controllable
    assert capabilities.limits.context_tokens == context_tokens
    assert capabilities.limits.max_output_tokens == max_output_tokens


@pytest.mark.parametrize("model_id", ["deepseek-v4-flash", "deepseek-v4-pro"])
def test_builtin_deepseek_structured_output_is_protocol_specific(
    model_id: str,
) -> None:
    catalog = ModelCapabilityCatalog.builtin()
    anthropic = catalog.models[("deepseek", model_id, "anthropic_messages")]
    openai = catalog.models[("deepseek", model_id, "openai_chat_completions")]

    assert not anthropic.structured_output.json_object
    assert not anthropic.structured_output.json_schema
    assert openai.structured_output.json_object
    assert not openai.structured_output.json_schema


def test_builtin_minimax_capabilities_follow_official_protocol_boundaries() -> None:
    catalog = ModelCapabilityCatalog.builtin()
    m2_anthropic = catalog.models[("minimax", "MiniMax-M2.7", "anthropic_messages")]
    m2_openai = catalog.models[("minimax", "MiniMax-M2.7", "openai_chat_completions")]
    m3 = catalog.models[("minimax", "MiniMax-M3", "openai_chat_completions")]

    assert m2_anthropic.tools.call and m2_openai.tools.call
    assert m2_anthropic.tools.choice == ("none", "auto", "required", "named")
    assert m2_openai.tools.choice == ()
    assert not m2_anthropic.tools.parallel
    assert not m2_openai.structured_output.json_object
    assert not m2_openai.structured_output.json_schema
    assert m2_openai.reasoning.supported
    assert not m2_openai.reasoning.controllable
    assert m2_openai.limits.context_tokens == 204_800

    assert ("minimax", "MiniMax-M3", "anthropic_messages") not in catalog.models
    assert m3.modalities.input == ("text", "image", "video")
    assert m3.reasoning.supported and m3.reasoning.controllable
    assert m3.limits.context_tokens == 1_000_000


def test_builtin_zhipu_capabilities_follow_official_protocol_boundaries() -> None:
    catalog = ModelCapabilityCatalog.builtin()
    openai = catalog.models[("zhipu", "glm-5.2", "openai_chat_completions")]
    anthropic = catalog.models[("zhipu", "glm-5.2", "anthropic_messages")]
    vision = catalog.models[("zhipu", "glm-5v-turbo", "openai_chat_completions")]

    assert openai.tools.call
    assert openai.tools.choice == ("auto",)
    assert not openai.tools.parallel
    assert openai.structured_output.json_object
    assert not openai.structured_output.json_schema
    assert not anthropic.structured_output.json_object
    assert not anthropic.structured_output.json_schema
    assert not anthropic.reasoning.supported
    assert not vision.structured_output.json_object


def test_builtin_moonshot_capabilities_follow_current_official_boundaries() -> None:
    catalog = ModelCapabilityCatalog.builtin()
    k3_openai = catalog.models[("moonshot", "kimi-k3", "openai_chat_completions")]
    k3_anthropic = catalog.models[("moonshot", "kimi-k3", "anthropic_messages")]
    k27_openai = catalog.models[
        ("moonshot", "kimi-k2.7-code", "openai_chat_completions")
    ]
    k26_openai = catalog.models[("moonshot", "kimi-k2.6", "openai_chat_completions")]

    assert k3_openai.modalities.input == ("text", "image", "video")
    assert k3_anthropic.modalities.input == ("text", "image")
    assert k3_openai.tools.choice == ("none", "auto", "required")
    assert k3_anthropic.tools.choice == ("none", "auto", "required")
    assert k3_openai.structured_output.json_schema
    assert k3_anthropic.structured_output.json_schema
    assert k3_openai.reasoning.supported and k3_openai.reasoning.controllable
    assert k3_anthropic.reasoning.supported and k3_anthropic.reasoning.controllable
    assert k3_openai.limits.context_tokens == 1_000_000

    assert k27_openai.modalities.input == ("text", "image", "video")
    assert k27_openai.tools.choice == ("none", "auto")
    assert k27_openai.reasoning.supported
    assert not k27_openai.reasoning.controllable
    assert k27_openai.limits.context_tokens == 262_144

    assert k26_openai.modalities.input == ("text", "image", "video")
    assert k26_openai.tools.choice == ("none", "auto", "named")
    assert k26_openai.reasoning.supported and k26_openai.reasoning.controllable
    assert k26_openai.limits.context_tokens == 262_144

    for retired in ("kimi-k2-250711", "kimi-k2-thinking", "kimi-k2.5"):
        assert not any(
            provider == "moonshot" and model_id == retired
            for provider, model_id, _ in catalog.models
        )


def test_builtin_alibaba_omni_capabilities_follow_official_model_boundaries() -> None:
    catalog = ModelCapabilityCatalog.builtin()
    turbo = catalog.models[
        ("alibaba_cloud", "qwen-omni-turbo", "openai_chat_completions")
    ]
    assert turbo.modalities.input == ("text", "image", "audio", "video")
    assert turbo.modalities.output == ("text", "audio")
    assert turbo.streaming.output == ("text", "audio")
    assert not turbo.tools.call
    assert not turbo.structured_output.json_object
    assert not turbo.reasoning.supported

    flash = catalog.models[
        ("alibaba_cloud", "qwen3.5-omni-flash", "openai_chat_completions")
    ]
    plus = catalog.models[
        ("alibaba_cloud", "qwen3.5-omni-plus", "openai_chat_completions")
    ]
    assert flash.modalities.output == plus.modalities.output == ("text", "audio")
    assert flash.tools.call and plus.tools.call
    assert not flash.structured_output.json_object
    assert plus.structured_output.json_object
    assert not flash.structured_output.json_schema
    assert not plus.structured_output.json_schema
    assert not flash.reasoning.supported
    assert not plus.reasoning.supported

    captioner = catalog.models[
        (
            "alibaba_cloud",
            "qwen3-omni-30b-a3b-captioner",
            "openai_chat_completions",
        )
    ]
    assert captioner.modalities.input == ("audio",)
    assert captioner.modalities.output == ("text",)
    assert not captioner.tools.call
    assert not captioner.structured_output.json_object
    assert not captioner.reasoning.supported
    assert captioner.limits.context_tokens == 65_536
    assert captioner.limits.max_output_tokens == 32_768


def test_builtin_alibaba_structured_output_follows_official_model_boundaries() -> None:
    catalog = ModelCapabilityCatalog.builtin()
    records = {
        model_id: capabilities
        for (provider, model_id, protocol), capabilities in catalog.models.items()
        if provider == "alibaba_cloud" and protocol == "openai_chat_completions"
    }

    assert {
        model_id
        for model_id, capabilities in records.items()
        if capabilities.structured_output.json_schema
    } == {
        "qwen3.7-max",
        "qwen3.7-plus",
        "qwen3.8-flash",
        "qwen3.8-max",
        "qwen4-35b-a3b",
        "qwen4-max",
    }
    assert {
        model_id
        for model_id, capabilities in records.items()
        if capabilities.structured_output.json_object
    } == {
        "qwen-coder-turbo",
        "qwen-max",
        "qwen-plus",
        "qwen-vl-max",
        "qwen2.5-32b-instruct",
        "qwen2.5-72b-instruct",
        "qwen3-14b",
        "qwen3-235b-a22b",
        "qwen3-235b-a22b-instruct-2507",
        "qwen3-30b-a3b",
        "qwen3-30b-a3b-instruct-2507",
        "qwen3-32b",
        "qwen3-8b",
        "qwen3-coder-30b-a3b-instruct",
        "qwen3-coder-480b-a35b-instruct",
        "qwen3-max",
        "qwen3-vl-235b-a22b-instruct",
        "qwen3-vl-30b-a3b-instruct",
        "qwen3-vl-32b-instruct",
        "qwen3-vl-8b-instruct",
        "qwen3-vl-plus",
        "qwen3.5-122b-a10b",
        "qwen3.5-27b",
        "qwen3.5-35b-a3b",
        "qwen3.5-397b-a17b",
        "qwen3.5-omni-plus",
        "qwen3.5-plus",
        "qwen3.6-plus",
        "qwen3.7-max",
        "qwen3.7-plus",
        "qwen3.8-27b",
        "qwen3.8-flash",
        "qwen3.8-max",
        "qwen3.8-omni-flash",
        "qwen4-35b-a3b",
        "qwen4-max",
    }


def test_builtin_alibaba_visual_inputs_follow_official_model_boundaries() -> None:
    catalog = ModelCapabilityCatalog.builtin()
    records = {
        model_id: capabilities
        for (provider, model_id, protocol), capabilities in catalog.models.items()
        if provider == "alibaba_cloud" and protocol == "openai_chat_completions"
    }
    expected_video = {
        "qvq-max",
        "qwen-omni-turbo",
        "qwen-vl-max",
        "qwen2.5-vl-32b-instruct",
        "qwen3-vl-235b-a22b-instruct",
        "qwen3-vl-235b-a22b-thinking",
        "qwen3-vl-30b-a3b-instruct",
        "qwen3-vl-30b-a3b-thinking",
        "qwen3-vl-32b-instruct",
        "qwen3-vl-32b-thinking",
        "qwen3-vl-8b-instruct",
        "qwen3-vl-8b-thinking",
        "qwen3-vl-plus",
        "qwen3.5-122b-a10b",
        "qwen3.5-27b",
        "qwen3.5-35b-a3b",
        "qwen3.5-397b-a17b",
        "qwen3.5-omni-flash",
        "qwen3.5-omni-plus",
        "qwen3.5-plus",
        "qwen3.6-plus",
        "qwen3.7-plus",
        "qwen3.8-27b",
        "qwen3.8-flash",
        "qwen3.8-max",
        "qwen3.8-omni-flash",
        "qwen4-35b-a3b",
        "qwen4-max",
    }

    assert {
        model_id
        for model_id, capabilities in records.items()
        if "video" in capabilities.modalities.input
    } == expected_video
    assert all(
        "image" in records[model_id].modalities.input for model_id in expected_video
    )


def test_builtin_alibaba_video_delivery_modes_are_model_specific() -> None:
    catalog = ModelCapabilityCatalog.builtin()
    frame_models = {
        "qwen-omni-turbo",
        "qwen-vl-max",
        "qwen3-vl-235b-a22b-instruct",
        "qwen3-vl-235b-a22b-thinking",
        "qwen3-vl-30b-a3b-instruct",
        "qwen3-vl-30b-a3b-thinking",
        "qwen3-vl-32b-instruct",
        "qwen3-vl-32b-thinking",
        "qwen3-vl-8b-instruct",
        "qwen3-vl-8b-thinking",
        "qwen3-vl-plus",
        "qwen3.5-122b-a10b",
        "qwen3.5-27b",
        "qwen3.5-35b-a3b",
        "qwen3.5-omni-flash",
    }
    native_models = {
        "qwen3.5-397b-a17b",
        "qwen3.5-omni-plus",
        "qwen3.5-plus",
        "qwen3.6-plus",
        "qwen3.7-plus",
        "qwen3.8-27b",
        "qwen3.8-flash",
        "qwen3.8-max",
    }

    for model_id in frame_models:
        video = catalog.models[
            ("alibaba_cloud", model_id, "openai_chat_completions")
        ].media_input.video
        assert video is not None
        assert video.delivery_modes == ("image_frames",)
    for model_id in native_models:
        video = catalog.models[
            ("alibaba_cloud", model_id, "openai_chat_completions")
        ].media_input.video
        assert video is None or "image_frames" not in video.delivery_modes


def test_builtin_alibaba_fixed_reasoning_models_are_not_controllable() -> None:
    catalog = ModelCapabilityCatalog.builtin()
    fixed_reasoning = {
        "qvq-max",
        "qwen3-235b-a22b-thinking-2507",
        "qwen3-next-80b-a3b-thinking",
        "qwen3-vl-235b-a22b-thinking",
        "qwen3-vl-30b-a3b-thinking",
        "qwen3-vl-32b-thinking",
        "qwen3-vl-8b-thinking",
        "qwq-plus",
    }
    non_reasoning_instruct = {
        "qwen3-235b-a22b-instruct-2507",
        "qwen3-30b-a3b-instruct-2507",
        "qwen3-coder-30b-a3b-instruct",
        "qwen3-coder-480b-a35b-instruct",
        "qwen3-next-80b-a3b-instruct",
        "qwen3-vl-235b-a22b-instruct",
        "qwen3-vl-30b-a3b-instruct",
        "qwen3-vl-32b-instruct",
        "qwen3-vl-8b-instruct",
    }

    for model_id in fixed_reasoning:
        reasoning = catalog.models[
            ("alibaba_cloud", model_id, "openai_chat_completions")
        ].reasoning
        assert reasoning.supported
        assert not reasoning.controllable
    for model_id in non_reasoning_instruct:
        reasoning = catalog.models[
            ("alibaba_cloud", model_id, "openai_chat_completions")
        ].reasoning
        assert not reasoning.supported
        assert not reasoning.controllable


@pytest.mark.parametrize(
    "name, structured, tools, reasoning",
    [
        ("text", False, False, False),
        ("text_structured", True, False, False),
        ("text_tools", False, True, False),
        ("text_tools_structured_reasoning", True, True, True),
    ],
)
def test_capability_presets_expand_to_complete_capabilities(
    name: str, structured: bool, tools: bool, reasoning: bool
) -> None:
    preset = CapabilityPresetCatalog.builtin().presets[name]
    capabilities = preset.materialize(context_tokens=32_768, max_output_tokens=4_096)

    assert capabilities.modalities.input == ("text",)
    assert capabilities.modalities.output == ("text",)
    assert capabilities.streaming.output == ("text",)
    assert capabilities.structured_output.json_object is structured
    assert capabilities.structured_output.json_schema is structured
    assert capabilities.tools.call is tools
    assert capabilities.reasoning.supported is reasoning
    assert capabilities.reasoning.controllable is reasoning
    assert capabilities.limits.context_tokens == 32_768
    assert capabilities.limits.max_output_tokens == 4_096


def test_catalog_from_mapping_is_strict_and_immutable() -> None:
    catalog = ProviderCatalog.from_mapping(
        {
            "schema_version": 1,
            "providers": {
                "custom": {
                    "display_name": "Custom",
                    "default_protocol": "openai_chat_completions",
                    "protocols": {
                        "openai_chat_completions": {
                            "protocol": "openai_chat_completions",
                            "base_url": "https://models.example.com/v1",
                            "authentication": "none",
                            "api_key_env": None,
                            "provider_options_schema": {
                                "type": "object",
                                "properties": {},
                                "additionalProperties": True,
                            },
                        }
                    },
                }
            },
        }
    )
    assert (
        catalog.providers["custom"].protocols["openai_chat_completions"].authentication
        == "none"
    )
    with pytest.raises(TypeError):
        catalog.providers["other"] = catalog.providers["custom"]  # type: ignore[index]
    with pytest.raises(TypeError):
        catalog.providers["custom"].protocols["other"] = catalog.providers[  # type: ignore[index]
            "custom"
        ].protocols["openai_chat_completions"]
    with pytest.raises(ValueError, match="unknown provider catalog fields"):
        ProviderCatalog.from_mapping(
            {"schema_version": 1, "providers": {}, "unknown": True}
        )


@pytest.mark.parametrize(
    "mutate, match",
    [
        (
            lambda provider: provider.update(
                {"protocols": ["openai_chat_completions"]}
            ),
            "protocols must be an object",
        ),
        (
            lambda provider: provider["protocols"][  # type: ignore[index]
                "openai_chat_completions"
            ].update({"unknown": True}),
            "unknown provider protocol preset fields",
        ),
        (
            lambda provider: provider["protocols"][  # type: ignore[index]
                "openai_chat_completions"
            ].update({"protocol": "anthropic_messages"}),
            "protocol must match",
        ),
        (
            lambda provider: provider.update({"default_protocol": "missing"}),
            "default_protocol",
        ),
    ],
)
def test_provider_catalog_rejects_invalid_protocol_projection(mutate, match) -> None:
    provider = {
        "display_name": "Custom",
        "default_protocol": "openai_chat_completions",
        "protocols": {
            "openai_chat_completions": {
                "protocol": "openai_chat_completions",
                "base_url": "https://models.example.com/v1",
                "authentication": "none",
                "api_key_env": None,
                "provider_options_schema": {},
            }
        },
    }
    mutate(provider)
    with pytest.raises((TypeError, ValueError), match=match):
        ProviderCatalog.from_mapping(
            {"schema_version": 1, "providers": {"custom": provider}}
        )
