# NVIDIA AI Aerial Sample Applications

A collection of example applications and reference implementations for the [NVIDIA AI Aerial](https://developer.nvidia.com/industries/telecommunications/ai-aerial) platform.

## Contents

- **[dapps/](dapps/)**: Distributed applications using the E3 interface
  for real-time RAN data processing and control, validated on
  [NVIDIA Aerial Testbed](https://docs.nvidia.com/aerial/testbed/latest/index.html).
- **[ocudu-aerial/](ocudu-aerial/)**: Split-6 reference stack for OCUDU and
  NVIDIA Aerial.
- **[asim-ran/](asim-ran/)**: An example AODT application running a 5G RAN
  simulation on the GPU, with channel emulation, L2 scheduling, and L1 PHY
  emulation.
- **[asim-mc/](asim-mc/)**: Mutual coupling modeling for wire-antenna arrays,
  used by AODT.

Additional sample applications targeting other parts of the AI Aerial platform will be added in future releases.

Each component versions independently; per-release changes are listed in its own `CHANGELOG.md`.

## NVIDIA AI Aerial™

NVIDIA AI Aerial™ Sample Applications are part of [NVIDIA AI Aerial™](https://developer.nvidia.com/industries/telecommunications/ai-aerial), a portfolio of accelerated computing platforms, software and tools to build, train, simulate, and deploy AI-native wireless networks. Learn more in [AI Aerial™ Documentation](https://docs.nvidia.com/aerial/index.html).

The following AI Aerial™ software is available as open source:

- NVIDIA AI Aerial™ Sample Applications (this repository)
- [NVIDIA Aerial™ CUDA-Accelerated RAN](https://github.com/NVIDIA/aerial-cuda-accelerated-ran)
- [NVIDIA Aerial™ Omniverse Digital Twin (client)](https://github.com/NVIDIA/aerial-omniverse-digital-twin)
- [NVIDIA Aerial™ Framework](https://github.com/NVIDIA/aerial-framework)
- [NVIDIA Aerial™ ISAC SDK](https://github.com/NVIDIA/aerial-isac-sdk)

Visit the [NVIDIA 6G Developer Program](https://developer.nvidia.com/6g-program) for software releases, 6G events and technical training for AI Aerial™.

## License

Each subdirectory is a project in its own right, with its own license:

- **[dapps/](dapps/)**: Apache License 2.0, see [`dapps/LICENSE`](dapps/LICENSE).
- **[ocudu-aerial/](ocudu-aerial/)**: Apache License 2.0, see [`ocudu-aerial/LICENSE`](ocudu-aerial/LICENSE). Third-party components are listed in [`ocudu-aerial/NOTICE`](ocudu-aerial/NOTICE).
- **[asim-ran/](asim-ran/)**: Apache License 2.0, see [`asim-ran/LICENSE`](asim-ran/LICENSE).
- **[asim-mc/](asim-mc/)**: Apache License 2.0, see [`asim-mc/LICENSE`](asim-mc/LICENSE).

## Contributing

This project is not accepting code contributions at this time. Bug reports, feature requests, and
documentation feedback are welcome through GitHub Issues. See [`CONTRIBUTING.md`](CONTRIBUTING.md).

## Security

Please do not report security vulnerabilities through GitHub. Use the contact points in
[`SECURITY.md`](SECURITY.md).
