# Chapter 5 Embodied AI and Control Loops

The clock of speech comes from a player, the clock of video from its frame rate, and the clock of a robot from its motors. A robot arm's controller has to execute an action every 20 milliseconds, and it does not stop to wait for a model that has not finished; if an action is late, the robot freezes, jitters or hits something.

This chapter introduces vision-language-action models (VLAs) and their control loops. One thing first: cesium does not serve any VLA today. The reason it is in Part I is that embodied AI pushes the clock to its hardest form, and has a feature that speech and video hide: one system often has several clocks at different rates at once. Once you understand it, it is easier to see why cesium puts the clock in its data structures rather than in some model's special logic.

## 1 Learning objectives

After this chapter you will be able to:

1. Explain how a VLA turns images and an instruction into actions, and the ways actions are represented.
2. Explain why action chunks let a slow model drive a fast control loop.
3. Tell synchronous from asynchronous execution, and explain the problem real-time chunking (RTC) solves.
4. Describe a robot's control loop with streams and clocks, and say where its deadlines come from.
5. Explain when a scheduling policy matters at all: why earliest deadline first is hardly better than round robin when identical robots share a card.

## 2 From language models to actions

### 2.1 VLAs

A **VLA** (vision-language-action) model adds an action output to a vision-language model. Its input is the camera images, the robot's own state (the angles of its joints) and an instruction such as "put the cup on the plate"; its output is how the robot should move next.

The earliest approach treated actions as text. RT-2 discretizes each dimension of an action into bins, each bin a token in the vocabulary, and the model generates actions as it would generate text. OpenVLA follows the same idea, with 7B parameters and 256 bins per action dimension.

The price of this is speed. RT-2's 55B model was deployed on several cloud TPUs and called over the network, at a control rate of only 1 to 3 Hz; the 5B version ran at about 5 Hz. OpenVLA runs at about 6 Hz on an RTX 4090. Dexterous manipulation often needs a control rate of 50 Hz or more.

### 2.2 Action chunks

The fix is to predict several steps at once. With **action chunks**, the model outputs the actions for the next H steps in one go; the controller executes them one by one at its own rate, and asks the model for the next chunk before it has finished. The model's inference rate can then be far below the control rate.

Two representative works:

- **ACT** (from the ALOHA project): a small model of about 80 million parameters, trained on data recorded at 50 Hz, that predicts a chunk of 100 steps at a time, in about 10 ms on an RTX 2080 Ti. It also takes a weighted average of what neighbouring chunks predict for the same moment (temporal ensembling), which smooths the motion.
- **π0**: a vision-language model with an "action expert" of about 300 million parameters attached, which generates continuous actions by flow matching (Chapter 4) rather than discrete tokens. It generates a chunk of 50 steps at a time, integrating the flow over 10 steps, in about 73 ms on an RTX 4090, for a control rate of up to 50 Hz. After executing 25 actions, that is 0.5 seconds, it infers the next chunk.

π0's structure deserves a second look: a large vision-language model reads the images and the instruction, and a small denoising network generates the actions. That is the same shape as the diffusion models of the previous chapter and the Thinker-Talker of Chapter 3: several models joined in a pipeline, each advancing its own way.

## 3 The clock of a control loop

### 3.1 Where deadlines come from

At 50 Hz a controller consumes an action every 20 ms. If a chunk of actions starts executing at time `start`, its p-th action is executed at `start + p / 50`. This is exactly the formula of Chapter 3's player, with the speaker replaced by a motor.

A chunk's deadline follows from it: if the current chunk has k actions left to execute, the next chunk must be ready within `k / 50` seconds, less a little margin. π0 starts inferring the next chunk after executing 25 actions, so inference has the 0.5 seconds of the 25 actions that are left.

### 3.2 Synchronous and asynchronous execution

The simplest way is **synchronous** execution: when a chunk is done, the robot stops and waits for the model to compute the next one before going on. The motion comes in jerks, and while it is stopped the robot does not respond to the world at all.

**Asynchronous** execution infers the next chunk while the current one is executing. The trouble is at the seam: the next chunk was generated from the observation at the start of inference, and by the time it is ready the robot has taken a few more steps along the old chunk, so the two chunks may not meet at the seam and the motion jumps.

**Real-Time Chunking** (RTC), from Physical Intelligence, solves the seam: when generating the next chunk, it freezes the actions that are certain to be executed during inference as known conditions, and has the model inpaint only the rest, as image inpainting does. It needs no retraining. At a control rate of 50 Hz the motion stays smooth even with more than 300 ms of inference delay (besides the paper, Physical Intelligence describes the work on [its own website](https://pi.website/research/real_time_chunking)). VLASH, SmolVLA and other works have also tried decoupling inference from execution.

<div align="center">
    <img src="./images/5-1-synchronous-and-asynchronous-execution.svg" alt="Timelines of synchronous execution, asynchronous execution and real-time chunking" width="800">
<p><em>Figure 1. Three ways to run action chunks</em></p>
</div>

The lesson of RTC is that inference delay need not be zero, but it must be **predictable**. As long as you know roughly when the next chunk will be ready, you know in advance which actions to freeze. This is the same point as in speech, where coming early is worth nothing and coming late is heard: what is wanted is being on time, not being as fast as possible.

### 3.3 Several rates

A robot system often has more than one clock. A hierarchical system uses a large model at 5 to 10 Hz to understand the scene and plan subtasks, and a small action network at 50 to 200 Hz to generate actions; the camera has a frame rate of its own, and a force sensor yet another rate. Each clock sets deadlines for the models downstream of it, and those deadlines come at different paces.

## 4 The view from an inference system

### 4.1 A robot is a pipeline

Described with streams and clocks, a system like π0 is:

- An input stream: the camera's images, with the camera's clock.
- A node: the vision-language model, which reads the images and the instruction.
- Another node: the action expert, which denoises for a fixed number of steps to generate a chunk of actions.
- An output stream: the actions, with the controller's clock; action p's deadline is the moment it is executed.

The output stream's clock sets the deadline of every step of the action expert, and, further upstream, the deadlines of the vision-language model. This is the same thing as the player's clock in Qwen3-Omni reaching all the way back to the thinker. Putting embodied AI into this description takes no new data structure. That is the property cesium wants: a new field should be a new pipeline, not a new branch in the scheduler.

### 4.2 When a scheduling policy matters

Putting the inference of many robots on one card looks like the place where earliest deadline first (EDF) shines. In practice it is more subtle. Armory measured a fleet of robots: when every robot is the same (the same model, the same control rate, the same task rhythm), EDF and plain round robin are almost indistinguishable, at 62.67 against 60.00 tasks completed a minute.

The reason is not hard to see: every robot's deadlines come at the same pace, so the order round robin gives is roughly the order by deadline anyway. For a scheduling policy to make a difference, **the deadlines must differ**: some urgent and some not, some behind and some ahead. Heterogeneous, multi-rate systems have such differences, for example a 5 Hz planning model and a 100 Hz action network sharing a card, or several kinds of robot sharing one server.

The same conclusion holds for speech, and Part II uses it again and again: 16 answers that arrive at once with the same length have exactly the same deadlines at the start, and EDF has nothing to compare. But a batch cannot hold all 16; the few served first say a few words, which pushes back the deadline of their next sound, while the ones not yet served have said nothing, and so the difference appears. Ordered by deadline, the ones that have just started speak first (Part II, Chapter 4). EDF's value comes from difference, and the difference can come from the load itself or from who has already been served.

### 4.3 Where things stand

Inference systems that serve VLAs are still early. vLLM-Omni serves π0, π0.5 and GR00T as diffusion models, offers a real-time interface for robot policies, and supports RTC on GR00T; SGLang's diffusion runtime also has staged scheduling for VLAs and π0.5. cesium does not serve any VLA today. Its roadmap lists heterogeneous, multi-rate VLA fleets as a later direction, to test whether the same scheduler generalizes to a third field without adding a branch.

## 5 What three modalities share

Chapters 3 to 5 together:

| Modality | Clock comes from | Typical rate | How the model advances | Late means |
|---|---|---|---|---|
| Speech output | A player | 24 kHz samples, 12.5 frames/s | Autoregressive, then a window | A stutter or silence is heard |
| Full-duplex call | A microphone and a player | 12.5 frames/s, a beat of 80 ms (MiniCPM-o: a second) | A step every beat | The answer falls behind; the conversation breaks |
| Video | Playback | 24 fps, delivered in clips | Denoising, then a window | Playback stops to wait |
| Robot | A controller | 20 to 200 Hz | Autoregressive or denoising, by chunks | The motion stops, jitters or collides |

What they share fits in a sentence: **the output is a stream with a clock, every position has a deadline, coming early is worth nothing, and coming late has a cost.** Part II, Chapter 1 starts from this sentence and derives the whole design of cesium.

## 6 Summary and exercises

### 6.1 Summary

A VLA turns images, the robot's state and an instruction into actions; the early ones treated actions as text tokens and ran at single-digit Hz. Action chunks let the model predict several future steps at once, so a slow model can drive a 50 Hz control loop; ACT and π0 are two representatives. A controller is a clock, and an action's deadline is the moment it is executed. Asynchronous execution infers the next chunk while the current one runs, and RTC solves the seam by freezing and inpainting, which asks for inference delay that is predictable rather than zero. A robot system often has several clocks at different rates. Describing a robot with streams and clocks needs no new data structure. A scheduling policy's value comes from differences between deadlines: when identical robots share a card, EDF is hardly better than round robin. cesium does not serve VLAs today.

### 6.2 Exercises

1. RT-2's 55B model runs at 1 to 3 Hz. If the controller wants 50 Hz, how long must an action chunk be at least?
2. π0 infers every 0.5 seconds, and inference takes 73 ms. What is its margin? Why not wait until the chunk is nearly done before inferring?
3. What goes wrong with synchronous execution, and with asynchronous execution? Which actions does RTC freeze, and why?
4. Draw a system of "a 5 Hz planning model plus a 100 Hz action network" with streams, nodes and clocks, and mark each stream's clock.
5. Why is EDF hardly better than round robin when identical robots share a card? What kind of fleet makes the difference larger?
6. Of the modalities in Chapters 3 to 5, which takes its deadlines from the input, and which from the output?

## References

- [RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control (Brohan et al., 2023)](https://arxiv.org/abs/2307.15818)
- [OpenVLA: An Open-Source Vision-Language-Action Model (Kim et al., 2024)](https://arxiv.org/abs/2406.09246)
- [Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware (ACT / ALOHA, Zhao et al., 2023)](https://arxiv.org/abs/2304.13705)
- [π0: A Vision-Language-Action Flow Model for General Robot Control (Black et al., 2024)](https://arxiv.org/abs/2410.24164)
- [Real-Time Execution of Action Chunking Flow Policies (RTC, Black et al., 2025)](https://arxiv.org/abs/2506.07339)
- [Real-Time Action Chunking (Physical Intelligence research page)](https://pi.website/research/real_time_chunking)
- [SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics (Shukor et al., 2025)](https://arxiv.org/abs/2506.01844)
- [VLASH: asynchronous VLA inference that decouples inference from execution (Tang et al., 2025)](https://arxiv.org/abs/2512.01031)
- [Armory: inference scheduling for robot fleets (EDF against round robin)](https://arxiv.org/html/2608.00337v1)
