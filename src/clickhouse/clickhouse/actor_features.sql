CREATE TABLE actor_features
(
    actor_id Int64,
    first_seen DateTime64(9, 'UTC'),

    stars_made_total UInt32,
    stars_made_1d UInt32,
    stars_made_3d UInt32,
    stars_made_14d UInt32,

    pushes_made_total UInt32,

    stars_received_total UInt32,
    stars_received_1d UInt32,
    stars_received_3d UInt32,
    stars_received_14d UInt32,

    unique_actor_logins UInt32,
    total_events UInt32,
    unique_repos UInt32,
    unique_event_types UInt32,

    issues_opened UInt32,
    issues_closed UInt32,
    pull_requests_opened UInt32,
    pull_requests_merged UInt32,
    comments_made UInt32,

    forks_made UInt32,
    repos_created UInt32,

    avg_time_between_events Float64,
    days_active UInt32,
    longest_streak UInt32,

    max_stars_given_per_hour UInt32,
    max_stars_received_per_hour UInt32,

    days_pushed UInt32,
    days_starred UInt32,

    PRIMARY KEY (actor_id)
)
ENGINE = MergeTree
ORDER BY actor_id;



INSERT INTO actor_features
WITH

/* -------------------------------------------------- */
/* first seen per actor                                */
/* -------------------------------------------------- */
first_seen AS (
    SELECT actor_id, min(created_at) AS first_seen
    FROM github_events
    WHERE actor_id IS NOT NULL
    GROUP BY actor_id
),

/* -------------------------------------------------- */
/* repo -> owner mapping                               */
/* -------------------------------------------------- */
repo_owner AS (
    SELECT
        repo_id,
        any(actor_id) AS owner_actor_id
    FROM github_events
    WHERE type = 'CreateEvent'
      AND payload_ref_type = 'repository'
    GROUP BY repo_id
),

/* -------------------------------------------------- */
/* stars received per owner (with time)               */
/* -------------------------------------------------- */
stars_received AS (
    SELECT
        r.owner_actor_id AS actor_id,
        e.created_at
    FROM github_events e
    INNER JOIN repo_owner r ON e.repo_id = r.repo_id
    WHERE e.type = 'WatchEvent'
),

/* -------------------------------------------------- */
/* avg time between events                             */
/* -------------------------------------------------- */
event_diffs AS (
    SELECT
        actor_id,
        avg(diff) AS avg_time_between_events
    FROM (
        SELECT
            actor_id,
            dateDiff(
                'second',
                lagInFrame(created_at)
                    OVER (PARTITION BY actor_id ORDER BY created_at),
                created_at
            ) AS diff
        FROM github_events
    )
    WHERE diff IS NOT NULL
    GROUP BY actor_id
),

/* -------------------------------------------------- */
/* longest streak of consecutive active days           */
/* -------------------------------------------------- */
streaks AS (
    SELECT
        actor_id,
        max(streak_len) AS longest_streak
    FROM (
        SELECT
            actor_id,
            count() AS streak_len
        FROM (
            SELECT
                actor_id,
                day,
                day - row_number()
                    OVER (PARTITION BY actor_id ORDER BY day) AS grp
            FROM (
                SELECT
                    actor_id,
                    toDate(created_at) AS day
                FROM github_events
                GROUP BY actor_id, day
            )
        )
        GROUP BY actor_id, grp
    )
    GROUP BY actor_id
),

/* -------------------------------------------------- */
/* max stars given per hour                            */
/* -------------------------------------------------- */
max_given AS (
    SELECT
        actor_id,
        max(cnt) AS max_stars_given_per_hour
    FROM (
        SELECT
            actor_id,
            toHour(created_at) AS h,
            count() AS cnt
        FROM github_events
        WHERE type = 'WatchEvent'
        GROUP BY actor_id, h
    )
    GROUP BY actor_id
),

/* -------------------------------------------------- */
/* max stars received per hour                         */
/* -------------------------------------------------- */
max_received AS (
    SELECT
        actor_id,
        max(cnt) AS max_stars_received_per_hour
    FROM (
        SELECT
            r.owner_actor_id AS actor_id,
            toHour(e.created_at) AS h,
            count() AS cnt
        FROM github_events e
        INNER JOIN repo_owner r ON e.repo_id = r.repo_id
        WHERE e.type = 'WatchEvent'
        GROUP BY actor_id, h
    )
    GROUP BY actor_id
)

SELECT
    e.actor_id,
    f.first_seen,

    /* stars made */
    countIf(e.type='WatchEvent') AS stars_made_total,
    countIf(e.type='WatchEvent' AND e.created_at <= f.first_seen + INTERVAL 1 DAY),
    countIf(e.type='WatchEvent' AND e.created_at <= f.first_seen + INTERVAL 3 DAY),
    countIf(e.type='WatchEvent' AND e.created_at <= f.first_seen + INTERVAL 14 DAY),

    countIf(e.type='PushEvent') AS pushes_made_total,

    /* stars received */
    countIf(sr.actor_id IS NOT NULL) AS stars_received_total,
    countIf(sr.created_at <= f.first_seen + INTERVAL 1 DAY),
    countIf(sr.created_at <= f.first_seen + INTERVAL 3 DAY),
    countIf(sr.created_at <= f.first_seen + INTERVAL 14 DAY),

    uniqExact(e.actor_login) AS unique_actor_logins,
    count() AS total_events,
    uniqExact(e.repo_id) AS unique_repos,
    uniqExact(e.type) AS unique_event_types,

    countIf(e.type='IssuesEvent' AND payload_action='opened'),
    countIf(e.type='IssuesEvent' AND payload_action='closed'),

    countIf(e.type='PullRequestEvent' AND payload_action='opened'),
    countIf(e.type='PullRequestEvent' AND payload_pull_request_merged=1),

    countIf(e.type IN ('IssueCommentEvent','PullRequestReviewCommentEvent')),

    countIf(e.type='ForkEvent'),
    countIf(e.type='CreateEvent' AND payload_ref_type='repository'),

    coalesce(any(ed.avg_time_between_events),0),

    uniqExact(toDate(e.created_at)),

    coalesce(any(st.longest_streak),0),

    coalesce(any(mg.max_stars_given_per_hour),0),
    coalesce(any(mr.max_stars_received_per_hour),0),

    uniqExactIf(toDate(e.created_at), e.type='PushEvent'),
    uniqExactIf(toDate(e.created_at), e.type='WatchEvent')

FROM github_events e
INNER JOIN first_seen f ON e.actor_id = f.actor_id
LEFT JOIN stars_received sr ON e.actor_id = sr.actor_id
LEFT JOIN event_diffs ed ON e.actor_id = ed.actor_id
LEFT JOIN streaks st ON e.actor_id = st.actor_id
LEFT JOIN max_given mg ON e.actor_id = mg.actor_id
LEFT JOIN max_received mr ON e.actor_id = mr.actor_id
GROUP BY e.actor_id, f.first_seen;
