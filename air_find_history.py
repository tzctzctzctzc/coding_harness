from air_event_forks import query
repos="'ansys/pyaedt-toolkit-template','bswck/configzen'"
columns=['head_sha','base_sha','merge_commit_sha','commit_id','original_commit_id']
where=' OR '.join("startsWith("+col+",'73b2fc9') OR startsWith("+col+",'42ed40f')" for col in columns)
print('ref match',query("SELECT repo_name,created_at,event_type,"+','.join(columns)+" FROM github_events WHERE repo_name IN ("+repos+") AND ("+where+") LIMIT 12"))
print('recent',query("SELECT repo_name,ref,groupArrayDistinct(12)(toStartOfHour(created_at)) hours FROM (SELECT * FROM github_events WHERE repo_name IN ("+repos+") AND event_type='PushEvent' AND created_at BETWEEN '2023-08-21' AND '2023-09-04' ORDER BY created_at DESC) GROUP BY repo_name,ref"))
