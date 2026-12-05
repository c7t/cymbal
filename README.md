# cymbal

A crash cymbal you play in the browser. Tap to strike, and tap quicker to
strike harder. Hold to choke.

The sound comes from a physical model: about 1500 vibration modes of a
tapered, domed bronze shell, each run as a damped oscillator in an
AudioWorklet (`worklet.js`). A stick strikes through a Hertz contact spring
and a hand chokes through a pad of dampers, both solved implicitly every
sample. A band-energy cascade stands in for the shell's nonlinearity, which
spreads a hard crash into high frequencies.

`bank.bin` holds the mode frequencies, decay rates and radial shapes. It is
generated from the model's mode solver, which lives elsewhere.
