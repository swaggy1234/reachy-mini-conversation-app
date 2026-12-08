"""Entrypoint for the Reachy Mini conversation app."""

from __future__ import annotations
import os
import sys
import math
import time
import asyncio
import logging
import argparse
import threading
from typing import TYPE_CHECKING, Any, Optional
from pathlib import Path
from collections.abc import Callable, Awaitable

import numpy as np
from fastapi import FastAPI, Request, Response

from reachy_mini import ReachyMini, ReachyMiniApp
from reachy_mini_conversation_app import app_lifecycle
from reachy_mini_conversation_app.utils import (
    parse_args,
    setup_logger,
    log_connection_troubleshooting,
)


if TYPE_CHECKING:
    from reachy_mini_conversation_app.console import LocalStream


_import_warmup_thread: threading.Thread | None = None


def start_import_warmup() -> threading.Thread:
    """Preload heavy modules in the background while the robot connects.

    The openai realtime tree (~1.5s on the robot) is needed by the realtime
    handler, but not before the robot / media pipelines are up. Importing it
    on a side thread overlaps that cost with robot initialization instead of
    paying it serially. Idempotent; errors are deferred to the real import
    site, which reports them with full context.
    """
    global _import_warmup_thread
    if _import_warmup_thread is None:

        def _preload() -> None:
            try:
                # AsyncOpenAI.realtime is a cached_property whose module tree
                # (~1.6s on the CM4) otherwise loads lazily INSIDE the ws
                # connect phase; same for the websockets client the SDK pulls
                # in __aenter__. Importing plain openai does NOT cover these.
                import openai.resources.realtime  # noqa: F401
                import websockets.asyncio.client  # noqa: F401

                import reachy_mini_conversation_app.huggingface_realtime  # noqa: F401
            except Exception:
                logging.getLogger(__name__).debug("Import warmup failed", exc_info=True)

        _import_warmup_thread = threading.Thread(target=_preload, name="import-warmup", daemon=True)
        _import_warmup_thread.start()
    return _import_warmup_thread


def _start_inactivity_timeout_thread(
    timeout_minutes: float,
    stream_manager: LocalStream,
    logger: logging.Logger,
    app_stop_event: threading.Event | None,
    go_to_sleep: Callable[[], dict[str, Any]] | None = None,
) -> threading.Thread:
    """Start a daemon that puts the app to sleep after inactivity."""
    timeout_seconds = timeout_minutes * 60.0

    def poll_inactivity_timeout() -> None:
        logger.info("App inactivity timeout enabled: %.1f minutes.", timeout_minutes)
        while app_stop_event is None or not app_stop_event.is_set():
            elapsed = stream_manager.seconds_since_activity()
            if elapsed >= timeout_seconds:
                logger.info("No activity for %.1f minutes; going to sleep.", elapsed / 60.0)
                try:
                    if go_to_sleep is not None:
                        go_to_sleep()
                    else:
                        stream_manager.close()
                except Exception as e:
                    logger.error("Error while going to sleep after inactivity timeout: %s", e)
                    try:
                        stream_manager.close()
                    except Exception as close_error:
                        logger.error("Error while closing stream manager after inactivity timeout: %s", close_error)
                return
            time.sleep(1.0)

    thread = threading.Thread(target=poll_inactivity_timeout, daemon=True)
    thread.start()
    return thread


def main() -> None:
    """Entrypoint for the Reachy Mini conversation app."""
    args, _ = parse_args()
    if args.command == "tool-spaces":
        from reachy_mini_conversation_app.tool_spaces import handle_tool_spaces_command

        logger = setup_logger(args.debug)
        try:
            raise SystemExit(handle_tool_spaces_command(args))
        except Exception as exc:
            logger.error("tool-spaces command failed: %s", exc)
            raise SystemExit(1) from exc
    run(args)


def run(
    args: argparse.Namespace,
    robot: ReachyMini = None,
    app_stop_event: Optional[threading.Event] = None,
    settings_app: Optional[FastAPI] = None,
    instance_path: Optional[str] = None,
) -> None:
    """Run the Reachy Mini conversation app."""
    start_import_warmup()
    # Putting these dependencies here makes the dashboard faster to load when the conversation app is installed
    from reachy_mini_conversation_app.moves import MovementManager
    from reachy_mini_conversation_app.config import (
        HF_LOCAL_CONNECTION_MODE,
        load_app_env,
        set_instance_path,
        get_hf_connection_selection,
        resolve_app_timeout_minutes,
        refresh_runtime_config_from_env,
    )
    from reachy_mini_conversation_app.startup_settings import (
        StartupSettings,
        load_startup_settings_into_runtime,
    )

    logger = setup_logger(args.debug)
    logger.info("Starting Reachy Mini Conversation App")
    set_instance_path(instance_path)
    startup_settings = StartupSettings()

    if instance_path is not None:
        try:
            env_path = Path(instance_path) / ".env"
            if env_path.exists():
                load_app_env(env_path)
                refresh_runtime_config_from_env()
                logger.info("Loaded instance configuration from %s", env_path)
        except Exception as e:
            logger.warning("Failed to load instance configuration: %s", e)

        try:
            startup_settings = load_startup_settings_into_runtime(instance_path)
        except Exception as e:
            logger.warning("Failed to load startup settings: %s", e)

    logger.info(
        "Configured Hugging Face realtime backend, connection mode: %s",
        get_hf_connection_selection().mode,
    )

    from reachy_mini_conversation_app.console import LocalStream
    from reachy_mini_conversation_app.tools.core_tools import ToolDependencies
    from reachy_mini_conversation_app.conversation_handler import ConversationHandler

    os.environ.setdefault("REACHY_MINI_PREVIEW_MODE", "mjpeg")
    os.environ.setdefault("REACHY_MINI_VISION_SOURCE", "sdk")
    if robot is None:
        try:
            robot_kwargs = {}
            if args.robot_name is not None:
                robot_kwargs["robot_name"] = args.robot_name

            logger.info("Initializing ReachyMini (SDK will auto-detect appropriate backend)")
            robot = ReachyMini(**robot_kwargs)

        except TimeoutError as e:
            logger.error(f"Connection timeout: Failed to connect to Reachy Mini daemon. Details: {e}")
            log_connection_troubleshooting(logger, args.robot_name)
            sys.exit(1)

        except ConnectionError as e:
            logger.error(f"Connection failed: Unable to establish connection to Reachy Mini. Details: {e}")
            log_connection_troubleshooting(logger, args.robot_name)
            sys.exit(1)

        except Exception as e:
            logger.error(f"Unexpected error during robot initialization: {type(e).__name__}: {e}")
            logger.error("Please check your configuration and try again.")
            sys.exit(1)

    stationary = bool(getattr(args, "stationary", False))
    no_startup_motion = bool(getattr(args, "no_startup_motion", False))
    supervised_shadow = os.getenv("REACHY_MINI_SUPERVISED_SHADOW") == "1"
    smoke_marker = None if stationary else os.getenv("REACHY_MINI_SUPERVISED_SMOKE_MARKER")
    voice_arm_marker = getattr(args, "supervised_voice_arm_marker", None)
    continuous_follow_voice = os.environ.get("REACHY_MINI_FOLLOW_VOICE_CONTINUOUS", "0").strip() == "1"
    # Operator opt-in: arm continuous Follow Voice at startup instead of waiting for the marker.
    # The marker path still clears motion faults, which never resume on their own.
    auto_arm_follow_voice = bool(
        voice_arm_marker
        and continuous_follow_voice
        and os.environ.get("REACHY_MINI_FOLLOW_VOICE_AUTO_ARM", "0").strip() == "1"
    )
    if voice_arm_marker:
        if stationary or supervised_shadow or smoke_marker:
            raise RuntimeError("Supervised Follow Voice cannot open an existing stationary, shadow or smoke-test lock")
        os.environ["REACHY_MINI_VOICE_ORIENT_MAX_STEP_DEG"] = "5"
    # Opt-in coordinated body and head orientation (head yaw limited relative to the body).
    coordinated_body = os.getenv("REACHY_MINI_COORDINATED_BODY") == "1"
    trial_step_deg = os.getenv("REACHY_MINI_SUPERVISED_TRIAL_STEP_DEG")
    orient_test_deg = os.getenv("REACHY_MINI_SUPERVISED_ORIENT_DEG")
    if orient_test_deg and not voice_arm_marker:
        raise RuntimeError("REACHY_MINI_SUPERVISED_ORIENT_DEG requires the supervised ARM marker")
    movement_manager = MovementManager(
        current_robot=robot,
        supervised_shadow=supervised_shadow,
        stationary=stationary,
        no_startup_motion=no_startup_motion,
        supervised_head_test=bool(smoke_marker and not supervised_shadow),
        supervised_voice_trial=bool(voice_arm_marker),
        coordinated_body=coordinated_body,
        trial_step_rad=math.radians(float(trial_step_deg)) if voice_arm_marker and trial_step_deg else None,
        orient_test_rad=math.radians(float(orient_test_deg)) if orient_test_deg else None,
        continuous_follow_voice=continuous_follow_voice and bool(voice_arm_marker),
        startup_wake=auto_arm_follow_voice,
    )
    movement_manager.prepare_for_start()

    deps = ToolDependencies(
        reachy_mini=robot,
        movement_manager=movement_manager,
        instance_path=instance_path,
        camera_enabled=not args.no_camera,
    )

    def build_handler(startup_voice: Optional[str] = None) -> ConversationHandler:
        """Build a Hugging Face realtime handler for the current runtime config."""
        from reachy_mini_conversation_app.huggingface_realtime import HuggingFaceRealtimeHandler

        hf_connection_selection = get_hf_connection_selection()
        transport_label = (
            "Hugging Face direct websocket"
            if hf_connection_selection.mode == HF_LOCAL_CONNECTION_MODE and hf_connection_selection.has_target
            else "Hugging Face session proxy"
        )
        logger.info("Using Hugging Face realtime handler (%s)", transport_label)
        return HuggingFaceRealtimeHandler(
            deps,
            instance_path=instance_path,
            startup_voice=startup_voice,
        )

    handler = build_handler(startup_settings.voice)

    stream_manager: LocalStream | None = None
    own_ui_server = None

    effective_settings_app = settings_app
    if args.ui and settings_app is None:
        effective_settings_app = FastAPI()

        @effective_settings_app.middleware("http")
        async def _no_cache(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
            """Serve everything no-store so browsers don't keep stale UI modules."""
            response = await call_next(request)
            response.headers["Cache-Control"] = "no-store"
            return response

    stream_manager = LocalStream(
        handler,
        robot,
        settings_app=effective_settings_app,
        instance_path=instance_path,
        handler_factory=build_handler,
        startup_voice=startup_settings.voice,
    )

    # The page is served immediately, so the API must be live before the slow startup work below.
    if effective_settings_app is not None:
        stream_manager._init_settings_ui_if_needed()

    go_to_sleep_lock = threading.Lock()
    go_to_sleep_requested = threading.Event()

    def go_to_sleep_and_stop_app() -> dict[str, Any]:
        """Put Reachy to sleep, then stop the current app."""
        if voice_arm_marker:
            return {"status": "sleep_unavailable_during_supervised_voice_trial"}
        if not go_to_sleep_lock.acquire(blocking=False):
            return {"status": "already_requested"}

        try:
            if go_to_sleep_requested.is_set():
                return {"status": "already_requested"}
            go_to_sleep_requested.set()

            logger.info("Going to sleep before stopping conversation app.")
            sleep_error: str | None = None

            try:
                movement_manager.sleep_robot()
            except Exception as e:
                sleep_error = f"{type(e).__name__}: {e}"
                logger.error("Failed to move Reachy Mini to sleep pose: %s", e)

            stop_current_app_requested = False
            if app_stop_event is None or not app_stop_event.is_set():
                stop_current_app_requested = app_lifecycle.request_stop_current_app(robot, logger)
            local_stop_requested = True
            if app_stop_event is not None:
                app_stop_event.set()
            else:
                try:
                    stream_manager.close()
                except Exception as e:
                    local_stop_requested = False
                    logger.error("Error while closing stream manager after go_to_sleep: %s", e)

            result: dict[str, Any] = {
                "status": "sleeping" if sleep_error is None else "stop_requested",
                "stop_current_app_requested": stop_current_app_requested,
                "local_stop_requested": local_stop_requested,
            }
            if sleep_error is not None:
                result["error"] = f"go_to_sleep movement failed: {sleep_error}"
            return result
        finally:
            go_to_sleep_lock.release()

    deps.go_to_sleep = go_to_sleep_and_stop_app

    def run_go_to_sleep_tool() -> dict[str, Any]:
        return app_lifecycle.run_go_to_sleep_tool(deps, logger)

    if args.ui and settings_app is None and effective_settings_app is not None:
        import uvicorn

        own_ui_server = uvicorn.Server(
            uvicorn.Config(effective_settings_app, host="0.0.0.0", port=7860, log_level="warning")
        )
        threading.Thread(target=own_ui_server.run, daemon=True, name="ui-server").start()
        logger.info("Web UI available at http://localhost:7860")

    try:
        app_lifecycle.initialize_tools_with_default_fallback(instance_path, logger)
    except Exception as e:
        logger.error("Failed to initialize tools: %s", e)
        sys.exit(1)

    # Each async service → its own thread/loop
    # REACHY_MINI_HEAD_TRACKING=0 keeps camera/CV on but disables face-follow motors (camera A/B tests).
    _head_tracking_env = os.environ.get("REACHY_MINI_HEAD_TRACKING", "0").strip().lower()
    _enable_head_tracking = not (
        stationary or no_startup_motion or args.no_camera or smoke_marker or voice_arm_marker
    ) and _head_tracking_env not in {
        "0",
        "false",
        "no",
        "off",
        "disable",
        "disabled",
    }
    # Start the motion worker first so set_head_tracking is handled immediately.
    movement_manager.start()
    movement_manager.set_head_tracking(_enable_head_tracking)
    if _enable_head_tracking:
        logger.info("Head face-follow ENABLED — centering starts as soon as faces are detected")
    else:
        logger.info("Head tracking disabled for this session (REACHY_MINI_HEAD_TRACKING)")
    from reachy_mini_conversation_app.people import PeopleGaze
    from reachy_mini_conversation_app.group_attention import SoundDirectionReader

    def face_bearing(u: int, v: int) -> float:
        try:
            pose = robot.look_at_image(u, v, perform_movement=False)
        except Exception as exc:
            raise RuntimeError(f"look_at_image failed for bearing ({u},{v}): {exc}") from exc
        return math.atan2(float(pose[1, 0]), float(pose[0, 0]))

    def captured_face_bearing(u: int, v: int, capture_pose: np.ndarray) -> float:
        """Anchor the SDK camera ray to the measured pose at image capture."""
        current = robot.get_current_head_pose()
        projected = robot.look_at_image(u, v, perform_movement=False)
        ray = capture_pose[:3, :3] @ current[:3, :3].T @ projected[:3, 0]
        return math.atan2(float(ray[1]), float(ray[0]))

    people = PeopleGaze(
        robot,
        movement_manager,
        instance_path,
        sound_reader=SoundDirectionReader(robot) if not args.no_camera else None,
        face_bearing=face_bearing if not args.no_camera else None,
        captured_face_bearing=captured_face_bearing if not args.no_camera else None,
        voice_enabled=getattr(args, "voice_identification", False),
    )
    deps.people = people
    movement_manager.set_motion_feedback_source(people.measured_motor_feedback)
    people.parcs_host = deps.parcs_host
    if not _enable_head_tracking:
        people.set_operator_gaze_mode("off")
    people.start()
    if voice_arm_marker:

        def wait_for_voice_trial_arm() -> None:
            marker = Path(voice_arm_marker)
            if auto_arm_follow_voice:
                logger.info("Follow Voice auto-arm enabled; arming once the microphone and camera are ready")
            else:
                logger.info("Supervised Follow Voice is locked until explicit local ARM")
            last_error = None
            while not (app_stop_event and app_stop_event.is_set()):
                time.sleep(0.1)
                if auto_arm_follow_voice:
                    armed = people.set_operator_gaze_mode(
                        "voice",
                        offscreen=True,
                        supervised_arm=True,
                        microphone_ready=stream_manager.supervised_voice_microphone_ready,
                    )
                    reason = armed.get("error")
                    if armed["ok"]:
                        deadline = time.monotonic() + 1.5
                        while (
                            time.monotonic() < deadline
                            and movement_manager.get_status()["voice_trial_result"] == "awaiting_arm"
                        ):
                            time.sleep(0.02)
                        reason = movement_manager.get_status()["voice_trial_result"]
                        if reason not in {
                            "awaiting_arm",
                            "arm_preflight_rejected",
                            "sdk_microphone_not_ready",
                            "trial_envelope_outside_limits",
                        }:
                            logger.info("Follow Voice auto-armed at startup (%s)", reason)
                            reason = None
                        else:
                            movement_manager.retry_voice_trial_preflight()
                    if reason is not None:
                        if reason != last_error:
                            last_error = reason
                            logger.info("Follow Voice auto-arm waiting: %s", reason)
                        time.sleep(1.0)
                        continue
                else:
                    try:
                        confirmation = marker.read_text().strip()
                        marker.unlink()
                    except FileNotFoundError:
                        continue
                    except OSError as exc:
                        logger.warning("Supervised Follow Voice arm unavailable: %s", exc)
                        return
                    if confirmation != "verified_stop_containment_head_support_and_exclusive_control":
                        logger.warning("Supervised Follow Voice arm rejected: missing physical safeguard confirmation")
                        return
                    armed = people.set_operator_gaze_mode(
                        "voice",
                        offscreen=True,
                        supervised_arm=True,
                        microphone_ready=stream_manager.supervised_voice_microphone_ready,
                    )
                    if not armed["ok"]:
                        logger.warning("Supervised Follow Voice arm rejected: %s", armed.get("error"))
                        return
                deadline = time.monotonic() + 1.0
                while (
                    time.monotonic() < deadline
                    and movement_manager.get_status()["voice_trial_result"] == "awaiting_arm"
                ):
                    time.sleep(0.02)
                if continuous_follow_voice:
                    # One ARM per session; MovementManager re-arms after timeouts and lost faces. A motion
                    # fault waits for the operator: writing the same marker again requests clearance, which
                    # succeeds only after verified recovery (fresh feedback, motors on, robot stationary).
                    logger.info("Continuous Follow Voice armed; write the marker again to clear a motion fault")
                    while not (app_stop_event and app_stop_event.is_set()):
                        time.sleep(0.2)
                        try:
                            confirmation = marker.read_text().strip()
                            marker.unlink()
                        except FileNotFoundError:
                            continue
                        except OSError:
                            continue
                        if confirmation != "verified_stop_containment_head_support_and_exclusive_control":
                            logger.warning("Motion fault clearance rejected: missing physical safeguard confirmation")
                            continue
                        result = "verifying_stationary"
                        for _ in range(20):
                            result = movement_manager.clear_motion_fault()
                            if result not in {"verifying_stationary"}:
                                break
                            time.sleep(0.4)
                        logger.info("Operator motion fault clearance: %s", result)
                    return
                # A successful handoff continues as face tracking until the caller leaves the view.
                while movement_manager.get_status()["voice_trial_result"] in {
                    "armed",
                    "seeking",
                    "face_handoff",
                    "face_tracking",
                }:
                    time.sleep(0.1)
                people.set_operator_gaze_mode("off")
                return

        threading.Thread(target=wait_for_voice_trial_arm, daemon=True, name="supervised-voice-arm").start()
    if smoke_marker and not supervised_shadow:

        def wait_for_supervised_smoke() -> None:
            marker = Path(smoke_marker)
            for _ in range(1200):
                time.sleep(0.25)
                try:
                    marker.unlink()
                except FileNotFoundError:
                    continue
                except OSError as exc:
                    logger.warning("Head smoke test marker unavailable: %s", exc)
                    return
                status = people.operator_gaze_status()
                if not status["camera_fresh"] or status["sdk_head_yaw_rad"] is None:
                    logger.warning("Head smoke test rejected: SDK camera or measured head feedback is stale")
                    return
                movement_manager.request_head_smoke_test(people.measured_head_feedback, people.sdk_camera_fresh)
                return

        threading.Thread(target=wait_for_supervised_smoke, daemon=True).start()
    # Re-assert after tracker start in case a tool/startup race cleared it.
    if _enable_head_tracking:
        movement_manager.set_head_tracking(True)
    logger.info("Multi-person tracking is on; gaze follows attributed speech and the selected audience.")

    timeout_minutes = resolve_app_timeout_minutes()
    if timeout_minutes is not None and not stationary and not voice_arm_marker:
        _start_inactivity_timeout_thread(timeout_minutes, stream_manager, logger, app_stop_event, run_go_to_sleep_tool)

    def poll_stop_event() -> None:
        """Poll the stop event to allow graceful shutdown.

        Deliberately does NOT put the robot to sleep: an external stop
        (mobile app, dashboard, app switch) means "stop this app", not
        "power the robot down" — the daemon returns it to the neutral
        pose afterwards, awake and ready for the next app. Sleeping is
        reserved for the explicit paths (the voice go_to_sleep tool and
        the inactivity timeout).
        """
        if app_stop_event is not None:
            app_stop_event.wait()

        logger.info("App stop event detected, shutting down...")
        try:
            stream_manager.close()
        except Exception as e:
            logger.error(f"Error while closing stream manager: {e}")

    if app_stop_event:
        threading.Thread(target=poll_stop_event, daemon=True).start()

    try:
        stream_manager.launch()
    except KeyboardInterrupt:
        logger.info("Keyboard interruption in main thread... closing server.")
    finally:
        if own_ui_server is not None:
            own_ui_server.should_exit = True

        # Stop the motion writes without changing the robot's posture. If
        # the shutdown came from the voice go_to_sleep tool the robot is
        # already in the sleep pose; on a plain stop it stays awake and
        # the daemon returns it to neutral once the process exits.
        people.stop()
        movement_manager.stop(reset_to_neutral=False)

        # Ensure media is explicitly closed before disconnecting
        try:
            people.close_sdk_media()
        except Exception as e:
            logger.debug(f"Error closing media during shutdown: {e}")

        # prevent connection to keep alive some threads
        robot.client.disconnect()
        time.sleep(1)
        logger.info("Shutdown complete.")


class ReachyMiniConversationApp(ReachyMiniApp):  # type: ignore[misc]
    """Reachy Mini Apps entry point for the conversation app."""

    custom_app_url = "http://0.0.0.0:7860/"
    dont_start_webserver = False

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Start preloading heavy imports before the robot/media init in wrapped_run."""
        start_import_warmup()
        super().__init__(*args, **kwargs)

    def run(self, reachy_mini: ReachyMini, stop_event: threading.Event) -> None:
        """Run the Reachy Mini conversation app."""
        asyncio.set_event_loop(asyncio.new_event_loop())

        args, _ = parse_args()

        instance_path = self._get_instance_path().parent
        run(
            args,
            robot=reachy_mini,
            app_stop_event=stop_event,
            settings_app=self.settings_app,
            instance_path=instance_path,
        )


if __name__ == "__main__":
    app = ReachyMiniConversationApp()
    try:
        app.wrapped_run()
    except KeyboardInterrupt:
        app.stop()
