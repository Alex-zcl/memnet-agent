# How could a brain link a new word to its meaning?

**Spectral associative memory · Open hypothesis v0.1 · 23 December 2026**  
[Русский](README.md) · [Equations](MODEL.md) · [Test plan](TESTS.md) · [References](EVIDENCE.md) · [Machine-readable map](hypothesis.json)

Imagine learning that a *lumar* is a transparent stone that glows when heated. An hour later someone asks what happens when you warm a lumar. Which change in a neural circuit would let the sound of the new word retrieve properties of the stone?

**Working claim.** Independent measurements of a cue and a target before pairing may predict the direction of the change in response after pairing. A stronger, separable claim is that relative phase helps determine how strongly the target is reinstated. These claims are untested here. All figures and numerical examples are synthetic.

## The coordinate trap

![One nonzero weight becomes 256 equal-length arrows. Their angles encode the location of the original entry. Both matrices have rank one.](figures/basis.svg)

Increase one entry of a 16 by 16 matrix by one. In the unitary Fourier basis the same update has 256 nonzero entries with magnitude 1/16. Their phases specify the original address. The norm and rank are unchanged. **A single physical change could produce widespread changes in measured spectral coefficients.** Counting coefficients cannot tell us how many synapses changed.

What would make a basis biologically interesting? Estimate it independently, constrain the learning rule and ask whether it predicts unseen observations. Candidate coordinates include the position of a population activity peak, spike timing relative to a local rhythm and slowly decaying traces of recent inputs. They require different measurements. A damped mode with dynamics $\dot z=(-\lambda+i\omega)z+b(t)$ samples the Laplace transform of its input history. The network could implement this through its dynamics without an explicit FFT.

## H1 · Predict a change before measuring it

![Measure the sound and object separately, form an outer product, then predict the response change on a new cue.](figures/binding.svg)

Estimate a unit key $k$ from the sound and a unit value $v$ from the object, independently of pairing. A minimal associative write is $\Delta W=\eta v k^\dagger$, with a positive real gain. It predicts

$$
\Delta y(q)=\eta v(k^\dagger q).
$$

For a matching cue the added response is $\eta v$. For an orthogonal cue it vanishes. This explains one retrieval step. Reasoning about heat requires additional mechanisms. This operation resembles unnormalized linear attention. There is no assumption of a complete biological transformer.

Fix the coordinates, response windows and gain using separate calibration data. Hold out entire learned pairs from model fitting. Test on a new voice, subtract a matched repetition control and compare predicted and measured changes. Evaluate out-of-sample squared error against habituation, shuffled pairings and regularized regression. Reliable changes outside the predicted subspace would count against this restricted write rule. Low rank alone does not distinguish Fourier coordinates from random rotations.

## H2 · Distinguish relative phase from amplitude

![The signed projection follows cosine from 1 to minus 1. The magnitude or a common rotation gives a flat score of 1.](figures/phase.svg)

Set $q=e^{i\theta}k$. A fixed signed readout $\operatorname{Re}(v^\dagger\Delta y)/\eta$ predicts $\cos\theta$. A magnitude readout stays at one. Rotating both key and cue together leaves their match unchanged. At 90 degrees the signed projection vanishes even though the recovered vector still has unit length for unit gain. The vertical axis measures a model score, not recall accuracy.

Predefine a reference. Compare phase features against spike count, timing, power and matched flexible temporal models. Check that the result survives controls for stimulus locking and signal leakage. A feature computed from a waveform can be useful without adding information beyond that waveform. If phase fails to improve generalization by a prespecified meaningful amount with narrow uncertainty bounds, weaken H2. A phase effect alone cannot establish the specific cosine readout.

## H3 · Distinguish two storage mechanisms

A compact alternative stores a superposition $M=\sum_j h_j\odot v_j$ with unit-modulus components of each $h_j$. Querying with $\overline{h_i}\odot M$ restores the desired value plus interference. For distinct Fourier columns as keys, a full matrix with normalized keys retrieves exactly. The compact model has expected squared interference $p-1$ before cleanup for $p$ independent, zero-mean isotropic unit values. This contrast is a mathematical prediction under controlled conditions. Unknown cleanup and correlated inputs complicate a comparison with human errors.

## Where the evidence stops

[Studies 1–3](EVIDENCE.md#cells) describe timing-dependent plasticity in human tissue, changes in resonance within rat neurons and diverse relaxation rates in macaques. [Studies 4–6](EVIDENCE.md#phase) distinguish a spatial population code from temporal spike phase. In one human spatial memory study, phase-locking strength was similar on successful and unsuccessful trials. [Studies 7–10](EVIDENCE.md#memory) motivate association and reinstatement. [Studies 11–13](EVIDENCE.md#models) describe computational precedents. These results do not establish this combined mechanism.

## Reproduce or challenge

Run `python demo.py` here with Python 3.10+ and NumPy 1.24+. It checks analytic identities, a two-write counterexample and competing phase readouts. It also compares interference across 1,024 random value dictionaries for each memory load. It prints JSON without downloading data. [DANDI 000940](https://dandiarchive.org/dandiset/000940) offers a starting point for an indirect phase analysis in episodic memory. It cannot establish how a new word changes individual synapses.

When contributing, name the claim, compare a competing mechanism, specify what would change your mind and include null results. Report data version, held-out units, uncertainty across subjects and code. Use [the claim map](hypothesis.json) for stable IDs. [CC BY 4.0 for text and figures, MIT for code](LICENSE.md).
