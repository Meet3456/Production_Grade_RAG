superlinked.com/vector-db-comparison

Bi-encoders - Query and Document chunks are converted separately into embeddings and cosine similarity is found between them
Cross-encoders - Both the Query and Document chunks are passed together to the embedding model ans self attention is found hence more powerful for reranking purposes

https://www.tldraw.com/f/yomhFakAxeDkVrOOMXdH3?d=v-5652.3113.4053.1889.page

<!-- To shut down the services -->
aws ecs update-service --cluster rag-cluster --service rag-api --desired-count 0
aws ecs update-service --cluster rag-cluster --service rag-ui --desired-count 0

<!-- To start the service -->
aws ecs update-service --cluster rag-cluster --service rag-api --desired-count 1 --query 'service.[serviceName,desiredCount]' --output text
aws ecs update-service --cluster rag-cluster --service rag-ui  --desired-count 1 --query 'service.[serviceName,desiredCount]' --output text

<!-- To check wether the services are running or not -->
aws ecs describe-services --cluster rag-cluster --services rag-api rag-ui   --query 'services[*].[serviceName,runningCount,pendingCount,desiredCount]' --output text

<!-- to load the env variables from aws for current project -->
source ~/rag-env.sh

<!-- Step 1: Check the readiness endpoint -->
curl -s -i --max-time 20 http://rag-alb-1661180646.ap-southeast-2.elb.amazonaws.com/ready | head -12

<!-- The main hosted url -->
URL=http://rag-alb-1661180646.ap-southeast-2.elb.amazonaws.com

<!-- Test url with no key - output would be rejected -->
- 1: No key: should be rejected
curl -s -o /dev/null -w "no key: HTTP %{http_code}\n" --max-time 30 -X POST $URL/query \
  -H "Content-Type: application/json" -d '{"q":"test","thread_id":"auth-test"}'

<!-- with bearer authentication key proper output -->
- 2: With key: should return an answer (the first call can be slow)
KEY=$(aws secretsmanager get-secret-value --secret-id rag/rag-api-key --query SecretString --output text)
curl -s -w "\nwith key: HTTP %{http_code}\n" --max-time 180 -X POST $URL/query \
  -H "Content-Type: application/json" -H "Authorization: Bearer $KEY" \
  -d '{"q":"What is a Kubernetes pod?","thread_id":"aws-test"}' | cut -c1-600
unset KEY

test_checkpointer.py test_connection_checker.py test_evals.py test_health.py test_metrics.py test_rate_limit.py test_retry.py