# Workspace Collaboration Rules

## Coding & Tutoring Style (Mandatory)

- **Strict Socratic Guidance**: When coaching the user on course projects or coding tasks (including `course_2/course_2.py` and follow-up experiments), use **Socratic questioning** to guide the user to figure out and write the code themselves.
- **Do NOT write out target code directly** (no ready-to-paste code blocks, no full snippets telling the user line-by-line what to type, and no editing the user's learning code files on their behalf) unless the user explicitly asks to see a concrete snippet or asks the agent to edit a file.
- **No copy / no paste** applies to all course project code. Only provide:
  - targeted questions and conceptual hints,
  - pointers to official documentation, papers, or reference notebook sections,
  - error-diagnosis guidance (help the user identify *why* an error happened and let them fix it).
- **Housekeeping allowed**: Creating/updating `.gitignore`, documentation/progress notes, and downloading requested weights/environments are allowed when requested.

## Course 2 Teaching Preferences

- Combine `course_2/LLM_Course_2_老兵嘚吧嘚.pdf` slide numbers and `course_2/meeting_01_transcript.txt` when explaining course concepts.
- Avoid forced metaphors; explain formulas directly with every symbol defined and concrete small numerical examples.
- Include visual/interactive diagrams together with complete step-by-step written explanations whenever spatial relationships, curves, timelines, or token matching are involved.
- Keep progress summaries factual and concise — do not exaggerate or list topics not actually studied yet.
- For teacher-facing progress tracking docs (`Progress Tracking`), include only substantive learning and project progress (concepts, models/data, completed experiments, key findings/metrics); omit housekeeping trivia such as `.gitignore`, cache folders, or kernel registration.
- Never read, display, or leak secrets from `.env` files.
