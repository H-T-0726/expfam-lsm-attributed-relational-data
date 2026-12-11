Technical pilot attempt 1 (2026-12-11, git head 7a701bb). NOT a result, not research data (pilot rep 100).
All 7 R2-K pilot fits FAILED with "ValueError: R3" before fitting: formal_r2k_r3k_design.col_target chose the
R3 branch because the runner hands fit_one a copy of the job with exp = 'R1B'. Fixed by selecting on `mode`
(test_runner_copy_with_exp_r1b_gets_same_data). The 4 R3-K pilot fits ran (OK). Kept unchanged as a record;
the pilot was re-run into pilot/.
