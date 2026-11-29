# Assignment 3: Addressing Complexity

- Motivation:
1. apply concept discussed in lectures to visualize a data set of some complexity
2. design and implement a visualisation comprised of more than a single static idiom (or chart type) OR that
requires a something more than a well-established chart typ

- Objectives:
1. Choose an interesting dataset, that necessitates visualisation with more than a single established chart
and that has some link to one of the following themes: Climate, Conflict, Technology or Migration
2. Design and implement a novel visualisation for this data set
3. Choose any tool (you may even use a combination of several)
4. Write a report, discussing your design in the context of the issues discussed in the course
5. Create a 2-minute presentation video

## Choice of Data
- Topic I want to do: Technology
- Propose an analysis question worth exploring through visualisation (Why does the data warrants visualisation)
    - Higher complexity will lead to high contribution but this should be balanced with feasibilty 
    - Avoid contributing effort on superfluous unnecessary detail
    - Example of complexity -> Think of Farr's visualisation. Something like that
- Complexity can be based on various criteria, including:
    - Volume: Large items (high dimensional, many attributes), many items, overall size
    - Variety: Multi-variate/varied attribute types, heterogenous, non-uniformly distributed 
    - Structure: task is related to complex relationships between elements
    - Visual complexity needed for the task: e.g. prone to over-plotting, many/complex graphical elements required

## Implementation: A novel visualisation 
- Requirement 0: Novelty: This merely means ‘individual’ and that you are NOT simply replicating an existing visualisation of your chosen data. i.e. either the dataset has not yet been visualized OR it has not been previously visualised in the way that you are going to visualise it.

- Requirement 1: at least one of the following should apply to the result
    - The overall visualisation uses more than one idiom, combined in an individual way (you’re not merely replicating an existing visualisation), OR
    - The visualisation uses an idiom that is unique in some way e.g., combining several encoding channels or a completely new idiom

- Requirement 2: visualisation must feature at least one of the following technical elements:
    - Multiple facets (atleast 2, see Lecture 10) e.g. small multiples, juxtaposition/superimposition/embedding of different idioms (see Lecture 10), OR
    - Animated/dynamic view (animation may be linear and passive i.e. without any input from user), OR
    - Interactive manipulation of the view (some form of real-time changes can be made by the user to what is show on screen)

Additional guidelines:
1. The full Visualisation should be visible on one page/screen (legible at approx. A4 size) without scrolling or turning the page (separate tabs should be avoided). You may allow the user to change the view interactively (e.g. modify some part of the view by clicking), but you should not submit several unconnected Visualisations
2. The submitted Visualisation should be a ‘finished product’; the user should be able view/use it without looking at your code or having to change your code/script (e.g. submitting just your raw jupyter notebook with instructions for the reader to change code in ‘line X’ is not acceptable)
3. The choice of (and number of) idioms used should be justified and not merely to 'show off’ (“function over form”, see Lecture 11)

## Choice of Tool
- I am thinking: jupyter notebook or python's matplotli
- AVOID: using a third-party black-box solution that has been specifically created to visualize your
dataset format with little/no design input from you

## Report 
- max 3 pages (not include references)
- 1 page image (screenshot)
- discuss:
    - The tools/technologies used and (in brief) any steps taken to pre-process the data; comment briefly on the reason why you chose the tool
    - The dataset : general description, more detailed analysis of dataset/data types, attribute types, derived attributes, why it is particularly complex that it necessitates visualisation
    - The tasks that you have intended to support in your visualisation (should be more than one)
    - A discussion about the novelty of the visualisation; if/why the implementation is particularly complex that it warrants visualisation
    - Encoding channels and idioms (including interactive operations, if any) AND a justification for why particular encodings are used
    - A critical analysis of the strengths and weaknesses of the Visualisation
    - the discussion may be supported with additional images, but these must be included within the 3-page limit 

## Presentation
- A presentation video of max 2 minutes outlining the overall project
    - This should essentially summarise the main points of your technical report, supported by visuals of your Visualisation artefact
    - Use captions or voice-over to provide a short self-contained presentation (i.e., it should be independently comprehensible even for someone who hasn’t seen your report or artefact)
    -  note that these may be made privately available to students in the class (and future classes) to view as an example. If you wish to remain anonymous, do not include your name in the video (meta-data on the page will be removed in any case).

## Rubric
- Excellent (70-100%)
    - Quality of the implemented solution [Weighting = 0.5]: All deliverables submitted on time and in line with the specification. The artefact submitted successfully visualizes the data, demonstrates a high degree of novelty and complexity, and is highly effective in achieving the intended data Visualisation task(s) using the idioms employed. The Visualisation is easily understandable by a third party and doesn’t distort the presented data or information. The visualisation avoids excessive superfluidity or clutter
    - Quality of presentation [Weighting = 0.5]: All deliverables submitted on time and in line with the specification. The process report paper and video together clearly describe the data, task, idioms and encodings channels employed to allow assessment of the project. Video and report are well put together, clear and concise with minimal errors and suitable references. The discussion summarizes the artefact very well; clearly expresses the complexity/novelty of the Visualisation; explains/justifies the design choices made; provides a meaningful analysis/critique of the developed artefact.

## Deliverables
1. Technical Report 
- This should be in PDF format of upto 3-pages (+ references/declarations)
- For marking reasons, you should not add the report inside a zip file; and should not submit it as a link
2. A LINK to a presentation video of max 2 minutes outlining the overall project DO NOT SUBMIT THE ACTUAL VIDEO ON BLACKBOARD (ONLY A LINK)
3. Visualisation “artefact” i.e. the actual visual output or programme that you have created, this could be:
- a link to your interactive visualization if it is online
- a locally executable binary (you must provide instructions on how to run it);
- a video if the visualization is animated but non-interactive
- or a high resolution image/PDF if it is static
- You MUST submit a link to download the project source files and data set
- DO NOT SUBMIT ANY FILE LARGER THAN 10 MB ON BLACKBOARD (ONLY A LINK)