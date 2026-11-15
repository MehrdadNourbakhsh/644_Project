CREATE TABLE repo_features
(
    repo_id Int64,

    first_seen DateTime64(9, 'UTC'),

    stars_received_total UInt32,
    stars_received_1d UInt32,
    stars_received_3d UInt32,
    stars_received_14d UInt32,

    forks_received_total UInt32,

    unique_contributors UInt32,

    total_events UInt32,
    unique_event_types UInt32,

    issues_opened UInt32,
    issues_closed UInt32,

    pull_requests_opened UInt32,
    pull_requests_merged UInt32,

    comments_received UInt32,

    pushes_received UInt32,

    avg_time_between_events Float64,
    days_active UInt32,

    max_stars_received_per_hour UInt32,
    max_forks_received_per_hour UInt32,

    avg_issue_resolution_time Float64,

    is_fork UInt8,

    PRIMARY KEY (repo_id)
)
ENGINE = MergeTree
ORDER BY repo_id;


/* ============================================================
   INSERT
   ============================================================ */

INSERT INTO repo_features
WITH

/* -------------------------------------------------- */
/* first seen per repo                                */
/* -------------------------------------------------- */
repo_first_seen AS (
    SELECT repo_id, min(created_at) AS first_seen
    FROM github_events
    WHERE repo_id IS NOT NULL
    GROUP BY repo_id
),

/* -------------------------------------------------- */
/* avg time between events (per repo)                 */
/* -------------------------------------------------- */
repo_event_diffs AS (
    SELECT
        repo_id,
        avg(diff) AS avg_time_between_events
    FROM (
        SELECT
            repo_id,
            dateDiff(
                'second',
                lagInFrame(created_at)
                    OVER (PARTITION BY repo_id ORDER BY created_at),
                created_at
            ) AS diff
        FROM github_events
        WHERE repo_id IS NOT NULL
    )
    WHERE diff IS NOT NULL
    GROUP BY repo_id
),

/* -------------------------------------------------- */
/* max stars received per hour (per repo)             */
/* -------------------------------------------------- */
repo_max_stars AS (
    SELECT
        repo_id,
        max(cnt) AS max_stars_received_per_hour
    FROM (
        SELECT
            repo_id,
            toHour(created_at) AS h,
            count() AS cnt
        FROM github_events
        WHERE repo_id IS NOT NULL
          AND type = 'WatchEvent'
        GROUP BY repo_id, h
    )
    GROUP BY repo_id
),

/* -------------------------------------------------- */
/* max forks received per hour (per repo)             */
/* -------------------------------------------------- */
repo_max_forks AS (
    SELECT
        repo_id,
        max(cnt) AS max_forks_received_per_hour
    FROM (
        SELECT
            repo_id,
            toHour(created_at) AS h,
            count() AS cnt
        FROM github_events
        WHERE repo_id IS NOT NULL
          AND type = 'ForkEvent'
        GROUP BY repo_id, h
    )
    GROUP BY repo_id
),

/* -------------------------------------------------- */
/* avg issue resolution time (seconds), per repo      */
/* Requires an issue identifier column: payload_issue_id */
/* -------------------------------------------------- */
issue_lifetimes AS (
    SELECT
        repo_id,
        avg(dateDiff('second', opened_at, closed_at)) AS avg_issue_resolution_time
    FROM (
        SELECT
            repo_id,
            payload_issue_id AS issue_id,
            minIf(created_at, type = 'IssuesEvent' AND payload_action = 'opened') AS opened_at,
            minIf(created_at, type = 'IssuesEvent' AND payload_action = 'closed') AS closed_at
        FROM github_events
        WHERE repo_id IS NOT NULL
          AND type = 'IssuesEvent'
          AND payload_issue_id IS NOT NULL
          AND payload_action IN ('opened','closed')
        GROUP BY repo_id, issue_id
    )
    WHERE opened_at IS NOT NULL
      AND closed_at IS NOT NULL
      AND closed_at >= opened_at
    GROUP BY repo_id
)

SELECT
    e.repo_id,
    rfs.first_seen,

    /* stars received */
    countIf(e.type = 'WatchEvent') AS stars_received_total,
    countIf(e.type = 'WatchEvent' AND e.created_at <= rfs.first_seen + INTERVAL 1 DAY)  AS stars_received_1d,
    countIf(e.type = 'WatchEvent' AND e.created_at <= rfs.first_seen + INTERVAL 3 DAY)  AS stars_received_3d,
    countIf(e.type = 'WatchEvent' AND e.created_at <= rfs.first_seen + INTERVAL 14 DAY) AS stars_received_14d,

    /* forks received */
    countIf(e.type = 'ForkEvent') AS forks_received_total,

    /* contributors interacting with repo */
    uniqExact(e.actor_id) AS unique_contributors,

    /* volume / diversity */
    count() AS total_events,
    uniqExact(e.type) AS unique_event_types,

    /* issues */
    countIf(e.type = 'IssuesEvent' AND e.payload_action = 'opened') AS issues_opened,
    countIf(e.type = 'IssuesEvent' AND e.payload_action = 'closed') AS issues_closed,

    /* PRs */
    countIf(e.type = 'PullRequestEvent' AND e.payload_action = 'opened') AS pull_requests_opened,
    countIf(e.type = 'PullRequestEvent' AND e.payload_pull_request_merged = 1) AS pull_requests_merged,

    /* comments received */
    countIf(e.type IN ('IssueCommentEvent', 'PullRequestReviewCommentEvent')) AS comments_received,

    /* pushes received */
    countIf(e.type = 'PushEvent') AS pushes_received,

    /* cadence */
    coalesce(any(red.avg_time_between_events), 0) AS avg_time_between_events,
    uniqExact(toDate(e.created_at)) AS days_active,

    /* burstiness */
    coalesce(any(rms.max_stars_received_per_hour), 0) AS max_stars_received_per_hour,
    coalesce(any(rmf.max_forks_received_per_hour), 0) AS max_forks_received_per_hour,

    /* issue resolution */
    coalesce(any(il.avg_issue_resolution_time), 0) AS avg_issue_resolution_time,

    /* fork flag (adjust column name to match your schema) */
    toUInt8(coalesce(any(e.payload_repository_fork), 0)) AS is_fork

FROM github_events e
INNER JOIN repo_first_seen rfs ON e.repo_id = rfs.repo_id
LEFT JOIN repo_event_diffs red ON e.repo_id = red.repo_id
LEFT JOIN repo_max_stars rms ON e.repo_id = rms.repo_id
LEFT JOIN repo_max_forks rmf ON e.repo_id = rmf.repo_id
LEFT JOIN issue_lifetimes il ON e.repo_id = il.repo_id

WHERE e.repo_id IS NOT NULL
GROUP BY
    e.repo_id,
    rfs.first_seen;
