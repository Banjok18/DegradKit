# Changelog

## 0.2.2.dev0 (unreleased)

- Adopt the DegradKit Core Noncommercial Research License 1.0 for this
  distribution. Commercial use requires separate written authorization.
  Earlier MIT grants remain in effect for material released under MIT.
- Include the license text and identifier in distribution metadata.
  Building requires setuptools 77.0.3 or later.
- Keep the closed-source web application and its branding outside the
  package license. Numerical methods and public APIs are unchanged.

## 0.2.1 2026-11-17

- Replace fixed-rho TEDP random-effect iterations with the joint-rho updates
  supplied in `V2-D-04-TEDP_parameter_estimation.py`.
- Update rho with lambda and d for eta effects; with eta and d for lambda
  effects; and with d for joint effects.
- Preserve the fixed-effect rho profile and refinement as initialization.
- Keep d=1 in linear fits, and count the estimated rho once in each fit.
- Align iteration case labels, final parameters, metadata and documentation.
- Reject requests to freeze rho in TEDP random-effect fits.
- Preserve the public module layout and `fit_model` argument names.
- Add a synthetic execution example and rho-specific regression tests.

The core numerical method retains the source saddlepoint likelihood and
posterior-moment EM-style iteration.

