//! Lists of searches with bounds that suit CI and a run by hand.

use super::CheckOptions;
use super::CheckReport;
use super::RateLimit;
use super::Shipped;
use super::Window;
use super::explore::Bounds;
use super::explore::explore_within;
use super::tables::ScheduleTables;
use crate::parallel_rt::ParallelApp;
use crate::planner::DistributedSchedule;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Display;
use core::fmt::Formatter;
use core::fmt::Result as FmtResult;
use core::time::Duration;
use cu29_traits::CuError;
use cu29_traits::CuResult;
use std::time::Instant;

/// The CopperLists of a [`Preset::Quick`] search.
const QUICK_COPPERLISTS: u64 = 3;
/// A debug build explores 200,000 to 230,000 states per second, so a search that is too
/// large stops after about 25 seconds.
const QUICK_MAX_STATES: usize = 5_000_000;
const EXTENSIVE_MAX_STATES: usize = 40_000_000;
/// Peak memory per state of a search of four workers at the budget of 40 million states.
const BYTES_PER_STATE: f64 = 145.0;

/// A list of searches to run on a schedule. See the [module documentation](super#presets).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Preset {
    /// Small searches for every test run, also in a debug build.
    Quick,
    /// Larger searches to start by hand, in a release build. They can take minutes and
    /// gigabytes.
    Extensive,
}

/// One search of a [`Preset`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PresetSearch {
    pub name: &'static str,
    pub options: CheckOptions,
}

impl Preset {
    /// The searches for a schedule with this built window and this many CopperLists per
    /// cycle.
    ///
    /// Every search launches more CopperLists than its window holds, so the window has to
    /// hold one back.
    pub fn searches(self, max_in_flight: usize, copperlists_per_cycle: u32) -> Vec<PresetSearch> {
        let cycle = copperlists_per_cycle as usize;
        let window = cycle.max(2).min(max_in_flight);
        // More than the window, which matters for long cycles.
        let above_window = |copperlists: u64| copperlists.max(window as u64 + 1);
        match self {
            Self::Quick => {
                let quick = CheckOptions {
                    copperlists: above_window(QUICK_COPPERLISTS),
                    max_states: QUICK_MAX_STATES,
                    ..CheckOptions::default()
                };
                [("one failure", 1, 0), ("one abort", 0, 1)]
                    .map(|(name, failures, aborts)| PresetSearch {
                        name,
                        options: CheckOptions {
                            failures,
                            aborts,
                            ..quick.clone()
                        },
                    })
                    .into()
            }
            Self::Extensive => extensive_searches(max_in_flight, cycle, window, above_window(4)),
        }
    }
}

fn extensive_searches(
    built: usize,
    cycle: usize,
    window: usize,
    copperlists: u64,
) -> Vec<PresetSearch> {
    let narrow = CheckOptions {
        copperlists,
        failures: 1,
        aborts: 1,
        // The rate mode of the build. Both modes together double a search.
        rate_limit: RateLimit::Configured,
        window: Window::Scaled(window),
        max_states: EXTENSIVE_MAX_STATES,
        require_complete: false,
        ..CheckOptions::default()
    };
    let (wide, wide_names) = if (cycle..=built).contains(&3) {
        (
            Window::Scaled(3),
            [
                "window of 3, one failure",
                "window of 3, one failure and one abort, no rate limit",
            ],
        )
    } else {
        (
            narrow.window,
            [
                "one failure (no window of 3 in this schedule)",
                "one failure and one abort, no rate limit (no window of 3 in this schedule)",
            ],
        )
    };
    [
        ("one failure and one abort", narrow.clone()),
        (
            "two failures",
            CheckOptions {
                failures: 2,
                aborts: 0,
                ..narrow.clone()
            },
        ),
        (
            wide_names[0],
            CheckOptions {
                window: wide,
                aborts: 0,
                ..narrow.clone()
            },
        ),
        (
            wide_names[1],
            CheckOptions {
                window: wide,
                rate_limit: RateLimit::Off,
                ..narrow.clone()
            },
        ),
        (
            "longer run, one failure",
            CheckOptions {
                copperlists: copperlists + 2,
                aborts: 0,
                ..narrow.clone()
            },
        ),
        (
            "built window, no faults",
            CheckOptions {
                copperlists: built as u64 + 1,
                failures: 0,
                aborts: 0,
                window: Window::AsBuilt,
                ..narrow
            },
        ),
    ]
    .map(|(name, options)| PresetSearch { name, options })
    .into()
}

/// A search that ran.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SearchReport {
    pub name: &'static str,
    pub report: CheckReport,
    pub elapsed: Duration,
}

impl SearchReport {
    /// Whether every run within `bounds` was part of this search. The searches of a preset
    /// differ in nothing but what is compared here.
    fn covers(&self, bounds: &Bounds<'_>) -> bool {
        let Self { report, .. } = self;
        let (wide, narrow) = (&report.options, &bounds.options);
        report.is_verified()
            && report.capacity == bounds.tables.capacity()
            && report.copperlists >= bounds.copperlists
            && wide.failures >= narrow.failures
            && wide.aborts >= narrow.aborts
            && (wide.rate_limit == RateLimit::Both || wide.rate_limit == narrow.rate_limit)
    }
}

/// A search that did not run, because an exhaustive one had covered it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeftOut {
    pub name: &'static str,
    pub covered_by: &'static str,
}

/// Outcome of the searches of a [`Preset`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PresetReport {
    pub preset: Preset,
    pub searches: Vec<SearchReport>,
    pub left_out: Vec<LeftOut>,
}

impl PresetReport {
    /// Whether every search was exhaustive and found no violation.
    pub fn is_verified(&self) -> bool {
        self.searches
            .iter()
            .all(|search| search.report.is_verified())
    }

    /// Why an application test fails on this report.
    pub(super) fn failure(&self) -> Option<String> {
        self.searches.iter().find_map(|search| {
            let SearchReport { name, report, .. } = search;
            if report.violation.is_some() {
                return Some(format!("The search '{name}' found a violation"));
            }
            if !report.complete {
                return report.options.require_complete.then(|| {
                    format!(
                        "The search '{name}' is incomplete, so it proves nothing. Narrow it \
                         with explicit `CheckOptions` and `assert_app`, or run \
                         `Preset::Extensive` in a release build"
                    )
                });
            }
            (report.options.require_window_limit && !report.reached.window_limit)
                .then(|| format!("The search '{name}' never had a launch held back by the window"))
        })
    }
}

impl Display for PresetReport {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        let Self {
            preset,
            searches,
            left_out,
        } = self;
        let max_states = searches
            .iter()
            .map(|search| search.report.options.max_states)
            .max()
            .unwrap_or_default();
        writeln!(
            f,
            "{preset:?} preset: up to {max_states} states and about {:.1} GB per search",
            max_states as f64 * BYTES_PER_STATE / 1e9
        )?;
        for SearchReport {
            name,
            report,
            elapsed,
        } in searches
        {
            writeln!(f, "\n[{preset:?}: {name}]")?;
            write!(f, "{report}")?;
            writeln!(f, "{:.1} s", elapsed.as_secs_f64())?;
        }
        if !left_out.is_empty() {
            writeln!(f)?;
        }
        for LeftOut { name, covered_by } in left_out {
            writeln!(f, "Left out: '{name}' is part of '{covered_by}'")?;
        }

        let names = |matches: fn(&CheckReport) -> bool| {
            searches
                .iter()
                .filter(|search| matches(&search.report))
                .map(|search| search.name)
                .collect::<Vec<_>>()
        };
        let exhaustive = names(|report| report.complete);
        let incomplete = names(|report| !report.complete && report.violation.is_none());
        let violated = names(|report| report.violation.is_some());
        write!(
            f,
            "\n{preset:?}: {} of {} searches exhaustive",
            exhaustive.len(),
            searches.len()
        )?;
        if !incomplete.is_empty() {
            write!(f, ", INCOMPLETE: {incomplete:?}")?;
        }
        match (violated.is_empty(), incomplete.is_empty()) {
            (true, true) => write!(f, ", no violation")?,
            (true, false) => write!(f, ", no violation found")?,
            (false, _) => write!(f, ", VIOLATION: {violated:?}")?,
        }
        let elapsed: Duration = searches.iter().map(|search| search.elapsed).sum();
        writeln!(f, ", {:.1} s", elapsed.as_secs_f64())
    }
}

fn check_tables(tables: &ScheduleTables<'_>, preset: Preset) -> CuResult<PresetReport> {
    let searches = preset.searches(tables.max_in_flight, tables.copperlists_per_cycle);
    check_searches(tables, preset, searches)
}

/// Runs `searches` in order, without those that an earlier one covers.
pub(super) fn check_searches(
    tables: &ScheduleTables<'_>,
    preset: Preset,
    list: Vec<PresetSearch>,
) -> CuResult<PresetReport> {
    let mut searches: Vec<SearchReport> = Vec::new();
    let mut left_out = Vec::new();
    for PresetSearch { name, options } in list {
        let bounds = Bounds::new(tables, &options)?;
        if let Some(search) = searches.iter().find(|search| search.covers(&bounds)) {
            left_out.push(LeftOut {
                name,
                covered_by: search.name,
            });
            continue;
        }
        let start = Instant::now();
        let report = explore_within::<Shipped>(&bounds)?;
        searches.push(SearchReport {
            name,
            report,
            elapsed: start.elapsed(),
        });
    }
    Ok(PresetReport {
        preset,
        searches,
        left_out,
    })
}

/// Runs the searches of `preset` on `schedule`. See
/// [`check_schedule`](super::check_schedule).
pub fn check_schedule_preset(
    schedule: &DistributedSchedule,
    preset: Preset,
) -> CuResult<PresetReport> {
    let steps = schedule.worker_steps()?;
    check_tables(&ScheduleTables::from_distributed(schedule, &steps)?, preset)
}

/// Runs the searches of `preset` on the schedule that is compiled into the application `A`.
/// Fails when `A` does not use the parallel runtime.
pub fn check_app_preset<A: ParallelApp>(preset: Preset) -> CuResult<PresetReport> {
    let schedule = A::PARALLEL_SCHEDULE
        .ok_or_else(|| CuError::from("The application has no parallel schedule"))?;
    check_tables(&ScheduleTables::from_compiled(schedule), preset)
}

/// Runs the searches of `preset` on the schedule that is compiled into the application `A`
/// and returns the report.
///
/// # Panics
///
/// When a search finds a violation, when an exhaustive one never had a launch held back by
/// the window, and when [`check_app_preset`] fails. With [`Preset::Quick`] also when a search
/// is incomplete. [`Preset::Extensive`] only reports that: print the report and read it.
pub fn assert_app_preset<A: ParallelApp>(preset: Preset) -> PresetReport {
    let report = match check_app_preset::<A>(preset) {
        Ok(report) => report,
        Err(error) => panic!("{error}"),
    };
    if let Some(failure) = report.failure() {
        panic!("{failure}\n{report}");
    }
    report
}
