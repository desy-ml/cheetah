import functools

import torch


def cache_transfer_map(func):
    """
    Decorator to cache the transfer map of an accelerator element based on its
    defining features, the beam energy and the particle species.
    """
    from cheetah.accelerator.element import Element
    from cheetah.particles.species import Species

    @functools.wraps(func)
    def wrapper(self: Element, energy: torch.Tensor, species: Species) -> torch.Tensor:
        # Caching is not supported if any of input tensors require gradients
        if any(
            x.requires_grad
            for x in (energy, species.num_elementary_charges, species.mass_eV)
        ):
            return func(self, energy, species)

        if not hasattr(self, "_cache"):
            self._cache = {}
        if func.__name__ not in self._cache:
            self._cache[func.__name__] = {}
        cache = self._cache[func.__name__]

        # Check if element features or call arguments have changed. Keep strong
        # references to tensor features so their memory addresses cannot be reused while
        # cached.
        features = [getattr(self, name) for name in self.defining_features]
        cached_features = cache.get("features")
        features_changed = (
            cached_features is None
            or len(features) != len(cached_features)
            or any(
                (
                    not (
                        isinstance(old, torch.Tensor)
                        and new is old
                        and new._version == old_version
                        and new.requires_grad == old_requires_grad
                    )
                    if isinstance(new, torch.Tensor)
                    else isinstance(old, torch.Tensor) or new != old
                )
                for new, (old, old_version, old_requires_grad) in zip(
                    features, cached_features
                )
            )
        )

        # Recompute the transfer map if element features or call arguments have changed
        if features_changed or any(
            not (
                passed.dtype == cached.dtype
                and passed.device == cached.device
                and passed.requires_grad == cached.requires_grad
                and torch.equal(passed, cached)
            )
            for passed, cached in zip(
                (energy, species.num_elementary_charges, species.mass_eV),
                (
                    cache.get("energy"),
                    cache.get("num_elementary_charges"),
                    cache.get("mass_eV"),
                ),
            )
        ):
            cache["result"] = func(self, energy, species)

            cache["features"] = [
                (
                    (f, f._version, f.requires_grad)
                    if isinstance(f, torch.Tensor)
                    else (f, None, None)
                )
                for f in features
            ]
            cache["energy"] = energy.clone()
            cache["num_elementary_charges"] = species.num_elementary_charges.clone()
            cache["mass_eV"] = species.mass_eV.clone()

        return cache["result"]

    return wrapper
