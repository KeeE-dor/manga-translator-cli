"""Pure synthetic unit tests for manga-translator-ui-cli (no GPU or network)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _isolate_cli_log_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep CLI run logs out of the repository's real result/ directory during tests."""
    monkeypatch.setenv("MANGA_TRANSLATOR_LOG_DIR", str(tmp_path / "_test_logs"))
    # Pytest collection of tests under PEP 420 cli_anything/manga_translator/ can register
    # cli_anything/manga_translator as top-level sys.modules['manga_translator'] and prepend
    # agent-harness/cli_anything to sys.path, shadowing the real engine package.
    repo_str = str(Path(__file__).resolve().parents[4])
    if sys.path[:1] != [repo_str]:
        if repo_str in sys.path:
            sys.path.remove(repo_str)
        sys.path.insert(0, repo_str)
    existing = sys.modules.get("manga_translator")
    if existing is not None:
        mod_file = str(getattr(existing, "__file__", "") or "")
        if "cli_anything" in mod_file:
            sys.modules.pop("manga_translator", None)

from cli_anything.manga_translator.tests.cases_agent import (
    test_agent_concurrent_false_sync_fallback as test_agent_concurrent_false_sync_fallback,
)
from cli_anything.manga_translator.tests.cases_agent import (
    test_agent_concurrent_lifecycle_retry_status_and_abort as test_agent_concurrent_lifecycle_retry_status_and_abort,
)
from cli_anything.manga_translator.tests.cases_agent import (
    test_agent_concurrent_resume_enqueues_skipped_translated_batch_for_render as test_agent_concurrent_resume_enqueues_skipped_translated_batch_for_render,
)
from cli_anything.manga_translator.tests.cases_agent import (
    test_agent_daemon_client_bypasses_system_proxy as test_agent_daemon_client_bypasses_system_proxy,
)
from cli_anything.manga_translator.tests.cases_agent import (
    test_agent_daemon_priority_and_drain as test_agent_daemon_priority_and_drain,
)
from cli_anything.manga_translator.tests.cases_agent import (
    test_agent_self_translate_batch_missing_glossary_and_render as test_agent_self_translate_batch_missing_glossary_and_render,
)
from cli_anything.manga_translator.tests.cases_agent import (
    test_daemon_idle_timeout_shutdown as test_daemon_idle_timeout_shutdown,
)
from cli_anything.manga_translator.tests.cases_architecture import (
    test_koharu_phase_c_audit_fixes as test_koharu_phase_c_audit_fixes,
)
from cli_anything.manga_translator.tests.cases_architecture import (
    test_phase1_contracts_and_infra_layering as test_phase1_contracts_and_infra_layering,
)
from cli_anything.manga_translator.tests.cases_architecture import (
    test_phase2_agent_translator_and_daemon_compat as test_phase2_agent_translator_and_daemon_compat,
)
from cli_anything.manga_translator.tests.cases_architecture import (
    test_phase2_translators_registry_and_contracts as test_phase2_translators_registry_and_contracts,
)
from cli_anything.manga_translator.tests.cases_architecture import (
    test_phase3a_engines_mtu_and_registry as test_phase3a_engines_mtu_and_registry,
)
from cli_anything.manga_translator.tests.cases_architecture import (
    test_phase3b_pipeline_pluggable_mock_engine_and_cdp_flush as test_phase3b_pipeline_pluggable_mock_engine_and_cdp_flush,
)
from cli_anything.manga_translator.tests.cases_architecture import (
    test_phase4_architecture_boundaries_ast as test_phase4_architecture_boundaries_ast,
)
from cli_anything.manga_translator.tests.cases_architecture import (
    test_phase_c_cli_engine_flags_and_doctor_koharu_severity as test_phase_c_cli_engine_flags_and_doctor_koharu_severity,
)
from cli_anything.manga_translator.tests.cases_architecture import (
    test_phase_c_koharu_builtin_pipeline_and_agent_rejection as test_phase_c_koharu_builtin_pipeline_and_agent_rejection,
)
from cli_anything.manga_translator.tests.cases_architecture import (
    test_phase_c_koharu_launcher_single_arg_and_backup_recovery as test_phase_c_koharu_launcher_single_arg_and_backup_recovery,
)
from cli_anything.manga_translator.tests.cases_architecture import (
    test_phase_c_koharu_page_id_chunked_import_and_resolution as test_phase_c_koharu_page_id_chunked_import_and_resolution,
)
from cli_anything.manga_translator.tests.cases_config import (
    test_apply_preset_missing_raises as test_apply_preset_missing_raises,
)
from cli_anything.manga_translator.tests.cases_config import (
    test_apply_preset_to_page_selected_and_all as test_apply_preset_to_page_selected_and_all,
)
from cli_anything.manga_translator.tests.cases_config import (
    test_cdp_incomplete_and_cli_error_message as test_cdp_incomplete_and_cli_error_message,
)
from cli_anything.manga_translator.tests.cases_config import (
    test_cli_auto_project_creation_on_inputs as test_cli_auto_project_creation_on_inputs,
)
from cli_anything.manga_translator.tests.cases_config import (
    test_cli_batch_pages_and_max_retries_defaults_in_help as test_cli_batch_pages_and_max_retries_defaults_in_help,
)
from cli_anything.manga_translator.tests.cases_config import (
    test_cli_check_api_and_mode_exclusivity as test_cli_check_api_and_mode_exclusivity,
)
from cli_anything.manga_translator.tests.cases_config import (
    test_cli_config_commands as test_cli_config_commands,
)
from cli_anything.manga_translator.tests.cases_config import (
    test_cli_config_dual_defaults_and_exclusivity as test_cli_config_dual_defaults_and_exclusivity,
)
from cli_anything.manga_translator.tests.cases_config import (
    test_cli_config_set_unset_autosave_and_dry_run as test_cli_config_set_unset_autosave_and_dry_run,
)
from cli_anything.manga_translator.tests.cases_config import (
    test_cli_config_set_via_api_and_config_file_exclusivity as test_cli_config_set_via_api_and_config_file_exclusivity,
)
from cli_anything.manga_translator.tests.cases_config import (
    test_cli_help_lists_all_command_groups as test_cli_help_lists_all_command_groups,
)
from cli_anything.manga_translator.tests.cases_config import (
    test_cli_project_new_info_status_profiles_json as test_cli_project_new_info_status_profiles_json,
)
from cli_anything.manga_translator.tests.cases_config import (
    test_cli_region_set_delete_and_session_undo as test_cli_region_set_delete_and_session_undo,
)
from cli_anything.manga_translator.tests.cases_config import (
    test_cli_reset_unified_config_does_not_nest_engine_sections as test_cli_reset_unified_config_does_not_nest_engine_sections,
)
from cli_anything.manga_translator.tests.cases_config import (
    test_cli_text_apply_missing_file_errors as test_cli_text_apply_missing_file_errors,
)
from cli_anything.manga_translator.tests.cases_config import (
    test_cli_text_export_and_apply_stdin as test_cli_text_export_and_apply_stdin,
)
from cli_anything.manga_translator.tests.cases_config import (
    test_cli_text_export_output_json_compact_receipt as test_cli_text_export_output_json_compact_receipt,
)
from cli_anything.manga_translator.tests.cases_config import (
    test_cli_text_qa_and_doctor_commands as test_cli_text_qa_and_doctor_commands,
)
from cli_anything.manga_translator.tests.cases_config import (
    test_clipped_page_range as test_clipped_page_range,
)
from cli_anything.manga_translator.tests.cases_config import (
    test_config_cli_set_rejects_deprecated_key as test_config_cli_set_rejects_deprecated_key,
)
from cli_anything.manga_translator.tests.cases_config import (
    test_config_ui_aux_files_glossaries_and_fonts as test_config_ui_aux_files_glossaries_and_fonts,
)
from cli_anything.manga_translator.tests.cases_config import (
    test_config_ui_post_origin_and_content_length_guards as test_config_ui_post_origin_and_content_length_guards,
)
from cli_anything.manga_translator.tests.cases_config import (
    test_config_ui_rejects_non_local_host_header as test_config_ui_rejects_non_local_host_header,
)
from cli_anything.manga_translator.tests.cases_config import (
    test_config_ui_rules_load_save_and_regex_validation as test_config_ui_rules_load_save_and_regex_validation,
)
from cli_anything.manga_translator.tests.cases_config import (
    test_config_ui_schema_save_and_export as test_config_ui_schema_save_and_export,
)
from cli_anything.manga_translator.tests.cases_config import (
    test_doctor_active_config_deps_checks as test_doctor_active_config_deps_checks,
)
from cli_anything.manga_translator.tests.cases_config import (
    test_doctor_check_gemlatch_calls_health_with_port_only as test_doctor_check_gemlatch_calls_health_with_port_only,
)
from cli_anything.manga_translator.tests.cases_config import (
    test_engine_params_parsing_validation_and_persistence as test_engine_params_parsing_validation_and_persistence,
)
from cli_anything.manga_translator.tests.cases_config import (
    test_load_style_presets_from_repo_config as test_load_style_presets_from_repo_config,
)
from cli_anything.manga_translator.tests.cases_koharu import (
    test_agent_router_koharu_and_mtu_session_isolation as test_agent_router_koharu_and_mtu_session_isolation,
)
from cli_anything.manga_translator.tests.cases_koharu import (
    test_koharu_agent_daemon_early_crash_fails_fast_and_cleans_config as test_koharu_agent_daemon_early_crash_fails_fast_and_cleans_config,
)
from cli_anything.manga_translator.tests.cases_koharu import (
    test_koharu_agent_restart_conflict_and_port_fallback as test_koharu_agent_restart_conflict_and_port_fallback,
)
from cli_anything.manga_translator.tests.cases_koharu import (
    test_koharu_engine_bridge_and_external_pipeline as test_koharu_engine_bridge_and_external_pipeline,
)
from cli_anything.manga_translator.tests.cases_koharu import (
    test_koharu_launcher_config_overlay_and_restore as test_koharu_launcher_config_overlay_and_restore,
)
from cli_anything.manga_translator.tests.cases_koharu import (
    test_koharu_openai_bridge_sync_and_stream as test_koharu_openai_bridge_sync_and_stream,
)
from cli_anything.manga_translator.tests.cases_koharu import (
    test_koharu_via_agent_bridge_full_lifecycle as test_koharu_via_agent_bridge_full_lifecycle,
    test_koharu_cdp_selector_batch_accounting_mtu_export_and_toml_inline as test_koharu_cdp_selector_batch_accounting_mtu_export_and_toml_inline,
)
from cli_anything.manga_translator.tests.cases_pipeline import (
    test_builtin_no_render_inpaint_runs_extract_before_inpaint as test_builtin_no_render_inpaint_runs_extract_before_inpaint,
)
from cli_anything.manga_translator.tests.cases_pipeline import (
    test_cli_engine_param_commands_and_pipeline_flag_forwarding as test_cli_engine_param_commands_and_pipeline_flag_forwarding,
)
from cli_anything.manga_translator.tests.cases_pipeline import (
    test_cli_glossary_commands_and_pipeline_help as test_cli_glossary_commands_and_pipeline_help,
)
from cli_anything.manga_translator.tests.cases_pipeline import (
    test_cli_pipeline_run_help_includes_concurrent_options as test_cli_pipeline_run_help_includes_concurrent_options,
)
from cli_anything.manga_translator.tests.cases_pipeline import (
    test_cli_pipeline_run_mutual_exclusion_enforcement as test_cli_pipeline_run_mutual_exclusion_enforcement,
)
from cli_anything.manga_translator.tests.cases_pipeline import (
    test_cli_pipeline_run_passes_translate_cmd as test_cli_pipeline_run_passes_translate_cmd,
)
from cli_anything.manga_translator.tests.cases_pipeline import (
    test_concurrent_pipeline_batch_fallback_to_single_page_retry as test_concurrent_pipeline_batch_fallback_to_single_page_retry,
)
from cli_anything.manga_translator.tests.cases_pipeline import (
    test_concurrent_pipeline_default_batch_pages_5_splits_6_pages as test_concurrent_pipeline_default_batch_pages_5_splits_6_pages,
)
from cli_anything.manga_translator.tests.cases_pipeline import (
    test_concurrent_pipeline_gpu_exception_exits_translator_promptly as test_concurrent_pipeline_gpu_exception_exits_translator_promptly,
)
from cli_anything.manga_translator.tests.cases_pipeline import (
    test_concurrent_pipeline_inpaint_with_no_render as test_concurrent_pipeline_inpaint_with_no_render,
)
from cli_anything.manga_translator.tests.cases_pipeline import (
    test_concurrent_pipeline_overlap_and_cache as test_concurrent_pipeline_overlap_and_cache,
)
from cli_anything.manga_translator.tests.cases_pipeline import (
    test_concurrent_pipeline_refusal_skip_does_not_stall as test_concurrent_pipeline_refusal_skip_does_not_stall,
)
from cli_anything.manga_translator.tests.cases_pipeline import (
    test_concurrent_pipeline_resume_skips_extracted_and_translated as test_concurrent_pipeline_resume_skips_extracted_and_translated,
)
from cli_anything.manga_translator.tests.cases_pipeline import (
    test_concurrent_pipeline_retry_fresh_chat_and_guidelines as test_concurrent_pipeline_retry_fresh_chat_and_guidelines,
)
from cli_anything.manga_translator.tests.cases_pipeline import (
    test_concurrent_pipeline_stage_failures_recorded as test_concurrent_pipeline_stage_failures_recorded,
)
from cli_anything.manga_translator.tests.cases_pipeline import (
    test_concurrent_pipeline_via_api_batch_fallback_refusal_and_glossary as test_concurrent_pipeline_via_api_batch_fallback_refusal_and_glossary,
)
from cli_anything.manga_translator.tests.cases_pipeline import (
    test_concurrent_pipeline_via_api_single_page_retry_uses_api_prompts_and_context as test_concurrent_pipeline_via_api_single_page_retry_uses_api_prompts_and_context,
)
from cli_anything.manga_translator.tests.cases_pipeline import (
    test_decoupled_glossary_serial_and_concurrent_ephemeral as test_decoupled_glossary_serial_and_concurrent_ephemeral,
)
from cli_anything.manga_translator.tests.cases_pipeline import (
    test_extract_requires_valid_json as test_extract_requires_valid_json,
)
from cli_anything.manga_translator.tests.cases_pipeline import (
    test_extract_translation_block_with_and_without_fences as test_extract_translation_block_with_and_without_fences,
)
from cli_anything.manga_translator.tests.cases_pipeline import (
    test_locked_save_json_atomic_and_concurrent as test_locked_save_json_atomic_and_concurrent,
)
from cli_anything.manga_translator.tests.cases_pipeline import (
    test_persistent_worker_resets_proc_on_timeout as test_persistent_worker_resets_proc_on_timeout,
)
from cli_anything.manga_translator.tests.cases_pipeline import (
    test_persistent_worker_respawns_after_timeout as test_persistent_worker_respawns_after_timeout,
)
from cli_anything.manga_translator.tests.cases_pipeline import (
    test_render_requires_success_and_file as test_render_requires_success_and_file,
)
from cli_anything.manga_translator.tests.cases_pipeline import (
    test_run_pipeline_cmd_mode_handoff_without_cmd as test_run_pipeline_cmd_mode_handoff_without_cmd,
)
from cli_anything.manga_translator.tests.cases_pipeline import (
    test_run_pipeline_cmd_mode_stdin_stdout as test_run_pipeline_cmd_mode_stdin_stdout,
)
from cli_anything.manga_translator.tests.cases_pipeline import (
    test_run_pipeline_serial_gemlatch_forwards_params_and_logs as test_run_pipeline_serial_gemlatch_forwards_params_and_logs,
)
from cli_anything.manga_translator.tests.cases_pipeline import (
    test_via_cdp_exclusivity_health_and_concurrent_pipeline as test_via_cdp_exclusivity_health_and_concurrent_pipeline,
)
from cli_anything.manga_translator.tests.cases_project import (
    test_apply_style_to_region_syncs_hex_and_rgb_colors as test_apply_style_to_region_syncs_hex_and_rgb_colors,
)
from cli_anything.manga_translator.tests.cases_project import (
    test_apply_translations_expands_dedup_and_punct_preserves_masks as test_apply_translations_expands_dedup_and_punct_preserves_masks,
)
from cli_anything.manga_translator.tests.cases_project import (
    test_apply_translations_keep_original_txt_true as test_apply_translations_keep_original_txt_true,
)
from cli_anything.manga_translator.tests.cases_project import (
    test_apply_translations_removes_original_txt_by_default as test_apply_translations_removes_original_txt_by_default,
)
from cli_anything.manga_translator.tests.cases_project import (
    test_audit_project_translations as test_audit_project_translations,
)
from cli_anything.manga_translator.tests.cases_project import (
    test_backend_runner_checks_translation_error_before_error as test_backend_runner_checks_translation_error_before_error,
)
from cli_anything.manga_translator.tests.cases_project import (
    test_cmd_invalid_utf8 as test_cmd_invalid_utf8,
)
from cli_anything.manga_translator.tests.cases_project import (
    test_export_manifest_dedup_pool_and_punct_passthrough as test_export_manifest_dedup_pool_and_punct_passthrough,
)
from cli_anything.manga_translator.tests.cases_project import (
    test_export_manifest_strips_masks_and_overlays as test_export_manifest_strips_masks_and_overlays,
)
from cli_anything.manga_translator.tests.cases_project import (
    test_export_manifest_untranslated_only_and_multiline_escape as test_export_manifest_untranslated_only_and_multiline_escape,
)
from cli_anything.manga_translator.tests.cases_project import (
    test_find_missing_entries_detects_dedup_and_regions as test_find_missing_entries_detects_dedup_and_regions,
)
from cli_anything.manga_translator.tests.cases_project import (
    test_get_original_txt_paths_handles_bracketed_filenames as test_get_original_txt_paths_handles_bracketed_filenames,
)
from cli_anything.manga_translator.tests.cases_project import (
    test_is_punctuation_only_cases as test_is_punctuation_only_cases,
)
from cli_anything.manga_translator.tests.cases_project import (
    test_order_regions_for_reading_fixes_rtl_horizontal_band_inversion as test_order_regions_for_reading_fixes_rtl_horizontal_band_inversion,
)
from cli_anything.manga_translator.tests.cases_project import (
    test_panel_aware_reading_order_and_detection as test_panel_aware_reading_order_and_detection,
)
from cli_anything.manga_translator.tests.cases_project import (
    test_parse_pages_spec_rejects_negative_and_malformed_ranges as test_parse_pages_spec_rejects_negative_and_malformed_ranges,
)
from cli_anything.manga_translator.tests.cases_project import (
    test_parse_patch_text_compact_tsv_with_style_column as test_parse_patch_text_compact_tsv_with_style_column,
)
from cli_anything.manga_translator.tests.cases_project import (
    test_parse_patch_text_json_formats as test_parse_patch_text_json_formats,
)
from cli_anything.manga_translator.tests.cases_project import (
    test_project_allows_chinese_as_direct_root as test_project_allows_chinese_as_direct_root,
)
from cli_anything.manga_translator.tests.cases_project import (
    test_project_create_save_open_roundtrip as test_project_create_save_open_roundtrip,
)
from cli_anything.manga_translator.tests.cases_project import (
    test_project_list_profiles_and_unknown_profile as test_project_list_profiles_and_unknown_profile,
)
from cli_anything.manga_translator.tests.cases_project import (
    test_project_natural_sort_order as test_project_natural_sort_order,
)
from cli_anything.manga_translator.tests.cases_project import (
    test_project_parse_pages_spec as test_project_parse_pages_spec,
)
from cli_anything.manga_translator.tests.cases_project import (
    test_project_refresh_statuses as test_project_refresh_statuses,
)
from cli_anything.manga_translator.tests.cases_project import (
    test_project_skips_chinese_and_work_subdirs as test_project_skips_chinese_and_work_subdirs,
)
from cli_anything.manga_translator.tests.cases_project import (
    test_refresh_invalid_artifacts as test_refresh_invalid_artifacts,
)
from cli_anything.manga_translator.tests.cases_project import (
    test_round1_audit_regressions as test_round1_audit_regressions,
)
from cli_anything.manga_translator.tests.cases_project import (
    test_run_logger_detail_levels_and_millisecond_ts as test_run_logger_detail_levels_and_millisecond_ts,
)
from cli_anything.manga_translator.tests.cases_project import (
    test_run_logger_env_var_isolation as test_run_logger_env_var_isolation,
)
from cli_anything.manga_translator.tests.cases_project import (
    test_run_logger_readable_companion_log as test_run_logger_readable_companion_log,
)
from cli_anything.manga_translator.tests.cases_project import (
    test_run_logger_sanitize_log_data_redacts_secrets as test_run_logger_sanitize_log_data_redacts_secrets,
)
from cli_anything.manga_translator.tests.cases_project import (
    test_run_logger_settings_cache_and_clean_logs as test_run_logger_settings_cache_and_clean_logs,
)
from cli_anything.manga_translator.tests.cases_project import (
    test_run_logger_usage_tokens_not_redacted_and_secrets_redacted as test_run_logger_usage_tokens_not_redacted_and_secrets_redacted,
)
from cli_anything.manga_translator.tests.cases_project import (
    test_session_snapshot_undo_redo_project_state as test_session_snapshot_undo_redo_project_state,
)
from cli_anything.manga_translator.tests.cases_project import (
    test_session_undo_redo_restores_page_json_and_preserves_masks as test_session_undo_redo_restores_page_json_and_preserves_masks,
)
from cli_anything.manga_translator.tests.cases_project import (
    test_session_undo_restores_deleted_region as test_session_undo_restores_deleted_region,
)
from cli_anything.manga_translator.tests.cases_project import (
    test_slice_manifest_batches_keeps_whole_pages as test_slice_manifest_batches_keeps_whole_pages,
)
from cli_anything.manga_translator.tests.cases_project import (
    test_slice_manifest_batches_splits_oversized_page as test_slice_manifest_batches_splits_oversized_page,
)
from cli_anything.manga_translator.tests.cases_project import (
    test_standalone_decoupling_no_desktop_or_server_dirs as test_standalone_decoupling_no_desktop_or_server_dirs,
)
from cli_anything.manga_translator.tests.cases_project import (
    test_work_and_export_collisions as test_work_and_export_collisions,
)
from cli_anything.manga_translator.tests.cases_translation import (
    test_api_call_failover_and_multimodal_payloads as test_api_call_failover_and_multimodal_payloads,
)
from cli_anything.manga_translator.tests.cases_translation import (
    test_api_resolve_settings_and_sanitized_inspect as test_api_resolve_settings_and_sanitized_inspect,
)
from cli_anything.manga_translator.tests.cases_translation import (
    test_cdp_anti_detection_hardening as test_cdp_anti_detection_hardening,
)
from cli_anything.manga_translator.tests.cases_translation import (
    test_cdp_anti_detection_recheck_fixes as test_cdp_anti_detection_recheck_fixes,
)
from cli_anything.manga_translator.tests.cases_translation import (
    test_cdp_review_fixes as test_cdp_review_fixes,
)
from cli_anything.manga_translator.tests.cases_translation import (
    test_cdp_review_fixes_unit as test_cdp_review_fixes_unit,
)
from cli_anything.manga_translator.tests.cases_translation import (
    test_cdp_thinking_stall_stops_and_retries_fresh_chat as test_cdp_thinking_stall_stops_and_retries_fresh_chat,
)
from cli_anything.manga_translator.tests.cases_translation import (
    test_cdp_thinking_stall_without_stop_button_and_meta_passthrough as test_cdp_thinking_stall_without_stop_button_and_meta_passthrough,
)
from cli_anything.manga_translator.tests.cases_translation import (
    test_gemlatch_transient_tool_error_retries_whole_batch_in_fresh_chat as test_gemlatch_transient_tool_error_retries_whole_batch_in_fresh_chat,
)
from cli_anything.manga_translator.tests.cases_translation import (
    test_load_prompt_instructions_yaml_json_txt as test_load_prompt_instructions_yaml_json_txt,
)
from cli_anything.manga_translator.tests.cases_translation import (
    test_no_static_cache_and_default_system_prompt_hq as test_no_static_cache_and_default_system_prompt_hq,
)
from cli_anything.manga_translator.tests.cases_translation import (
    test_prev_context_turns_and_api_multiturn_injection as test_prev_context_turns_and_api_multiturn_injection,
)
from cli_anything.manga_translator.tests.cases_translation import (
    test_serial_translate_via_api_batch_pages_no_typeerror as test_serial_translate_via_api_batch_pages_no_typeerror,
)
from cli_anything.manga_translator.tests.cases_translation import (
    test_session_glossary_lifecycle_and_parsing as test_session_glossary_lifecycle_and_parsing,
)
from cli_anything.manga_translator.tests.cases_translation import (
    test_translate_via_api_clears_glossary_in_finally_on_exception as test_translate_via_api_clears_glossary_in_finally_on_exception,
)
from cli_anything.manga_translator.tests.cases_translation import (
    test_translate_via_gemlatch_batches_and_missing_retry as test_translate_via_gemlatch_batches_and_missing_retry,
)
from cli_anything.manga_translator.tests.cases_translation import (
    test_translate_via_gemlatch_gateway_unreachable_exit_10 as test_translate_via_gemlatch_gateway_unreachable_exit_10,
)
from cli_anything.manga_translator.tests.cases_translation import (
    test_translate_via_gemlatch_needs_human_exit_4 as test_translate_via_gemlatch_needs_human_exit_4,
)
from cli_anything.manga_translator.tests.helpers import (
    _write_dummy_image as _write_dummy_image,
)
from cli_anything.manga_translator.tests.helpers import (
    _write_page_json as _write_page_json,
)
from cli_anything.manga_translator.tests.cases_roundtrip import (
    test_roundtrip_filename_matching as test_roundtrip_filename_matching,
    test_roundtrip_guide_generation_and_red_corners as test_roundtrip_guide_generation_and_red_corners,
    test_roundtrip_pipeline_cdp_mock_and_manual_cli as test_roundtrip_pipeline_cdp_mock_and_manual_cli,
    test_roundtrip_sift_align_and_direct_composite_lossless as test_roundtrip_sift_align_and_direct_composite_lossless,
)
