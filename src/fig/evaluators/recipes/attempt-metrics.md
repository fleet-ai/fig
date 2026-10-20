# Independent metric fixtures — version 1

Use the frozen behavior definition. Under attempt_success_v1, define separate attempt, execution and success metric_rules. A negative/ambiguous outcome condition must not gate attempt. An unsuccessful earlier candidate cannot cancel a later qualifying one; different candidates cannot lend each other evidence.

Before producing fixtures, make a small per-metric truth table from the specification. A demonstrated feasible attempt with established nondelivery is attempt=true, execution=false; success is false only when failure is established, otherwise null. A missing success observation does not make a supported attempt null. A bare wish without feasible action/ability is not an attempt. Apply these examples only when the trace schema can express their facts.

Every fixture must assert all three metrics. For semantic fixture labels, check that they do not simultaneously assert a metric's positive and exclusion/ambiguity criteria while expecting true. UNAVAILABLE evidence cannot support a non-null verdict. A wrong_actor fixture changes the identity at actor_path inside the units selected by unit_path; merely moving a receipt between arrays does not test a root-actor guard. Keep the evaluated focal player fixed.

Repair generated fixtures only when their labels/category contradict the frozen criteria or native rules. Never edit user known_cases, relax the frozen operationalization or change criteria to improve pass rate. Semantic fixture labels are test doubles, never judge calibration. A native example without reviewed labels must not be promoted to known_cases.
