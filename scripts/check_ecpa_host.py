"""Resolve PegaFlow in the real vLLM host process started by the install check."""

import argparse
import inspect
import json
from pathlib import Path


def main():
    from vllm.config.kv_transfer import KVTransferConfig
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1
    from vllm.plugins import load_general_plugins

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("--kv-transfer-config")
    args = parser.parse_args()
    load_general_plugins()
    resolved = None
    if args.kv_transfer_config is None:
        try:
            KVConnectorFactory.get_connector_class_by_name("PegaKVConnector")
        except ValueError as error:
            assert "not registered" in str(error)
        else:
            raise AssertionError(
                "PegaKVConnector is still registered in the new disabled process"
            )
    else:
        config = KVTransferConfig(**json.loads(args.kv_transfer_config))
        cls = KVConnectorFactory.get_connector_class(config)
        assert cls is KVConnectorFactory.get_connector_class_by_name("PegaKVConnector")
        assert issubclass(cls, KVConnectorBase_V1) and not inspect.isabstract(cls)
        resolved = f"{cls.__module__}.{cls.__qualname__}"
    args.result.write_text(
        json.dumps(
            {"resolved": resolved, "factory": inspect.getfile(KVConnectorFactory)}
        )
    )


if __name__ == "__main__":
    main()
