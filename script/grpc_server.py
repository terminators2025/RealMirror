#!/usr/bin/env python3
# Copyright 2025 ZTE Corporation.
# All Rights Reserved.
#
#    Licensed under the Apache License, Version 2.0 (the "License"); you may
#    not use this file except in compliance with the License. You may obtain
#    a copy of the License at
#
#         http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
#    WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
#    License for the specific language governing permissions and limitations
#    under the License.

import argparse
import time
from concurrent import futures
from typing import Optional

import grpc
import torch

from inference.grpc_server import BatchingInferenceEngine, InferenceServicer
from inference.model_loader import ModelLoader
from inference.proto import inference_pb2_grpc
from utility.logger import Logger


class GrpcInferenceServer:
    """Load a policy and expose it through the batching gRPC inference API."""

    def __init__(
        self,
        model_type: str,
        model_path: str,
        host: str = "0.0.0.0",
        port: int = 50055,
        workers: int = 10,
        max_batch_size: int = 8,
        batch_timeout: float = 0.05,
        temporal_ensemble_coeff: float = 0.01,
        n_action_steps: int = 30,
        max_ensemblers: int = 100,
        metrics_interval: float = 5.0,
    ) -> None:
        """
        Initialize the gRPC Inference Server.

        Args:
            model_type: Type of model to load, one of ``ModelLoader.SUPPORTED_MODELS``.
            model_path: Path to pretrained model.
            host: gRPC server host address.
            port: gRPC server port.
            workers: Number of gRPC worker threads.
            max_batch_size: Maximum batch size for inference.
            batch_timeout: Batch collection timeout in seconds.
            temporal_ensemble_coeff: Coefficient for temporal ensembling.
            n_action_steps: Number of action steps in model output.
            max_ensemblers: Maximum number of temporal ensemblers to cache.
            metrics_interval: Interval in seconds for metrics reporting.
        """
        self.model_type = model_type
        self.model_path = model_path
        self.host = host
        self.port = port
        self.workers = workers
        self.max_batch_size = max_batch_size
        self.batch_timeout = batch_timeout
        self.temporal_ensemble_coeff = temporal_ensemble_coeff
        self.n_action_steps = n_action_steps
        self.max_ensemblers = max_ensemblers
        self.metrics_interval = metrics_interval

        self.device: Optional[torch.device] = None
        self.model_loader: Optional[ModelLoader] = None
        self.inference_engine: Optional[BatchingInferenceEngine] = None
        self.grpc_server: Optional[grpc.Server] = None
        self.server_address: Optional[str] = None

    def _get_device(self) -> torch.device:
        """Determine and return the device to use for inference."""
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        Logger.info(f"Using device: {device}")
        return device

    def _load_and_configure_model(self) -> ModelLoader:
        """Load model and configure temporal ensemble parameters."""
        Logger.info(f"Loading {self.model_type} model from {self.model_path}")
        model_loader = ModelLoader(model_type=self.model_type, model_path=self.model_path, device=str(self.device))

        if not model_loader.load_model():
            raise RuntimeError("Failed to load inference model")

        Logger.info("Model loaded successfully")

        policy = model_loader.get_policy()
        if policy is None:
            raise RuntimeError("Failed to get policy from model loader")

        temporal_ensemble_coeff = model_loader.checkpoint_temporal_ensemble_coeff
        if temporal_ensemble_coeff is None:
            Logger.info(f"Using command-line temporal_ensemble_coeff: {self.temporal_ensemble_coeff}")
        else:
            Logger.info(f"Using model config temporal_ensemble_coeff: {temporal_ensemble_coeff}")
            self.temporal_ensemble_coeff = temporal_ensemble_coeff

        n_action_steps = getattr(policy.config, "n_action_steps", self.n_action_steps)
        Logger.info(f"Using n_action_steps: {n_action_steps}")
        self.n_action_steps = n_action_steps

        # CRITICAL: Disable model's internal temporal ensembling
        # BatchingInferenceEngine will handle temporal ensembling
        setattr(policy.config, "temporal_ensemble_coeff", None)
        policy.reset()
        Logger.info("Disabled model's internal temporal ensembling")

        return model_loader

    def _create_inference_engine(self) -> BatchingInferenceEngine:
        """Create and configure the batching inference engine."""
        assert self.model_loader is not None, "Model loader must be initialized first"

        return BatchingInferenceEngine(
            model_loader=self.model_loader,
            temporal_ensemble_coeff=self.temporal_ensemble_coeff,
            n_action_steps=self.n_action_steps,
            max_batch_size=self.max_batch_size,
            batch_timeout=self.batch_timeout,
            max_ensemblers=self.max_ensemblers,
            metrics_interval=self.metrics_interval,
        )

    def _create_grpc_server(self) -> grpc.Server:
        """Create and configure the gRPC server."""
        assert self.inference_engine is not None, "Inference engine must be initialized first"

        server = grpc.server(futures.ThreadPoolExecutor(max_workers=self.workers))
        inference_pb2_grpc.add_InferenceServiceServicer_to_server(InferenceServicer(self.inference_engine), server)

        self.server_address = f"{self.host}:{self.port}"
        server.add_insecure_port(self.server_address)

        return server

    def _run_server(self) -> None:
        """Start and run the gRPC server until interrupted."""
        assert self.inference_engine is not None, "Inference engine must be initialized first"
        assert self.grpc_server is not None, "gRPC server must be initialized first"

        try:
            self.inference_engine.start()
            self.grpc_server.start()
            Logger.info(f"gRPC server started on {self.server_address}")
            Logger.info("Server is ready to accept requests. Press Ctrl+C to stop.")

            while True:
                time.sleep(86400)

        except KeyboardInterrupt:
            Logger.info("Shutdown signal received")
        except Exception as e:
            Logger.error(f"An unexpected error occurred: {e}", exc_info=True)
        finally:
            self._shutdown()

    def _shutdown(self) -> None:
        """Shutdown the server and cleanup resources."""
        Logger.info("Stopping server and inference engine...")
        if self.grpc_server:
            self.grpc_server.stop(10)
        if self.inference_engine:
            self.inference_engine.stop()
        Logger.info("Shutdown complete")

    def serve(self) -> None:
        """Start the gRPC inference server."""
        Logger.info("Starting gRPC inference server...")

        try:
            self.device = self._get_device()
            self.model_loader = self._load_and_configure_model()
            self.inference_engine = self._create_inference_engine()
            self.grpc_server = self._create_grpc_server()
            self._run_server()

        except Exception as e:
            Logger.error(f"Fatal error during server initialization: {e}", exc_info=True)
            return


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="gRPC Inference Server")

    parser.add_argument(
        "--model_type",
        type=str,
        default="act",
        choices=ModelLoader.SUPPORTED_MODELS,
        help=f"Type of model to load (default: %(default)s). One of: {', '.join(ModelLoader.SUPPORTED_MODELS)}",
    )
    parser.add_argument("--model_path", type=str, required=True, help="Path to pretrained model")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="gRPC server host")
    parser.add_argument("--port", type=int, default=50055, help="gRPC server port")
    parser.add_argument("--workers", type=int, default=10, help="Number of gRPC worker threads")
    parser.add_argument("--max_batch_size", type=int, default=8, help="Maximum batch size for inference")
    parser.add_argument("--batch_timeout", type=float, default=0.05, help="Batch collection timeout in seconds")
    parser.add_argument(
        "--temporal_ensemble_coeff", type=float, default=0.01, help="Coefficient for temporal ensembling"
    )
    parser.add_argument("--n_action_steps", type=int, default=30, help="Number of action steps in model output")
    parser.add_argument(
        "--max_ensemblers", type=int, default=100, help="Maximum number of temporal ensemblers to cache"
    )
    parser.add_argument(
        "--metrics_interval", type=float, default=5.0, help="Interval in seconds for metrics reporting (default: 1.0)"
    )

    return parser.parse_args()


def main() -> None:
    """Main entry point."""
    args = parse_args()

    server = GrpcInferenceServer(
        model_type=args.model_type,
        model_path=args.model_path,
        host=args.host,
        port=args.port,
        workers=args.workers,
        max_batch_size=args.max_batch_size,
        batch_timeout=args.batch_timeout,
        temporal_ensemble_coeff=args.temporal_ensemble_coeff,
        n_action_steps=args.n_action_steps,
        max_ensemblers=args.max_ensemblers,
        metrics_interval=args.metrics_interval,
    )

    server.serve()


if __name__ == "__main__":
    main()
