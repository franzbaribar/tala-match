from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
import json
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# PDF and DOCX handling
PDF_READER = None
try:
    import PyPDF2
    PDF_READER = 'pypdf2'
except ImportError:
    try:
        import pdfplumber
        PDF_READER = 'pdfplumber'
    except ImportError:
        PDF_READER = None

try:
    import docx
except ImportError:
    docx = None

def index(request):
    """Main view for the resume screening application"""
    return render(request, 'screening/index.html')

def extract_text_from_pdf(file):
    """Extract text from PDF file using best available method"""
    if PDF_READER == 'pdfplumber':
        try:
            import pdfplumber
            with pdfplumber.open(file) as pdf:
                text = ""
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
                if text.strip():
                    print(f"✅ PDFPlumber extracted {len(text)} characters")
                    return text
        except Exception as e:
            print(f"❌ PDFPlumber error: {e}")
    
    if PDF_READER == 'pypdf2':
        try:
            import PyPDF2
            file.seek(0)
            pdf_reader = PyPDF2.PdfReader(file)
            text = ""
            for page in pdf_reader.pages:
                extracted = page.extract_text()
                if extracted:
                    text += extracted + "\n"
            if text.strip():
                print(f"✅ PyPDF2 extracted {len(text)} characters")
                return text
        except Exception as e:
            print(f"❌ PyPDF2 error: {e}")
    
    print("❌ No PDF reader available or extraction failed")
    return None

def extract_text_from_docx(file):
    """Extract text from DOCX file"""
    if docx is None:
        return None
    try:
        doc = docx.Document(file)
        text = "\n".join([paragraph.text for paragraph in doc.paragraphs])
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    text += "\n" + cell.text
        print(f"✅ DOCX extracted {len(text)} characters")
        return text if text.strip() else None
    except Exception as e:
        print(f"❌ DOCX error: {e}")
        return None

def remove_personal_info(text):
    """Remove personal identifiers to reduce bias"""
    text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '[EMAIL]', text)
    text = re.sub(r'\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b', '[PHONE]', text)
    text = re.sub(r'\(\d{3}\)\s*\d{3}[-.\s]?\d{4}', '[PHONE]', text)
    text = re.sub(r'\+?\d{10,}', '[PHONE]', text)
    text = re.sub(r'https?://[^\s]+', '[URL]', text)
    text = re.sub(r'\b(Mr\.|Mrs\.|Ms\.|Miss|Dr\.)\s+', '', text)
    return text

def normalize_text(text):
    """Normalize text for consistent matching - removes extra spaces, special chars"""
    text = text.lower()
    # Replace common separators with spaces
    text = re.sub(r'[/\-_|,;]', ' ', text)
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    return text

def extract_comprehensive_keywords(text, debug=False):
    """
    REFINED: Extract comprehensive list of skills with improved pattern matching
    Returns both normalized and display names
    """
    text_lower = normalize_text(text)
    
    # Skill database with improved patterns
    skill_database = {
        # AI/ML - Enhanced patterns
        'python': {
            'patterns': [r'\bpython\b', r'\bpy\b', r'python\s*3', r'python\s*2'],
            'display': 'Python'
        },
        'machine learning': {
            'patterns': [r'machine\s*learning', r'\bml\b', r'machine\s*learning\s*engineer', r'ml\s*engineer'],
            'display': 'Machine Learning'
        },
        'deep learning': {
            'patterns': [r'deep\s*learning', r'neural\s*network', r'deep\s*neural'],
            'display': 'Deep Learning'
        },
        'artificial intelligence': {
            'patterns': [r'artificial\s*intelligence', r'\bai\b', r'ai\s*engineer', r'ai\s*developer'],
            'display': 'Artificial Intelligence'
        },
        'tensorflow': {
            'patterns': [r'tensorflow', r'tensor\s*flow', r'\btf\b'],
            'display': 'TensorFlow'
        },
        'pytorch': {
            'patterns': [r'pytorch', r'py\s*torch'],
            'display': 'PyTorch'
        },
        'keras': {
            'patterns': [r'keras'],
            'display': 'Keras'
        },
        'nlp': {
            'patterns': [r'\bnlp\b', r'natural\s*language\s*processing', r'language\s*model', r'text\s*processing'],
            'display': 'NLP'
        },
        'computer vision': {
            'patterns': [r'computer\s*vision', r'image\s*recognition', r'image\s*processing', r'opencv'],
            'display': 'Computer Vision'
        },
        'generative ai': {
            'patterns': [r'generative\s*ai', r'gen\s*ai', r'\bllm\b', r'large\s*language\s*model'],
            'display': 'Generative AI'
        },
        'chatgpt': {
            'patterns': [r'chatgpt', r'chat\s*gpt', r'\bgpt\b', r'openai', r'gpt\s*3', r'gpt\s*4'],
            'display': 'ChatGPT/GPT'
        },
        'prompt engineering': {
            'patterns': [r'prompt\s*engineering', r'prompt\s*design', r'prompt\s*optimization'],
            'display': 'Prompt Engineering'
        },
        'ai governance': {
            'patterns': [r'ai\s*governance', r'responsible\s*ai', r'ai\s*ethics', r'ethical\s*ai'],
            'display': 'AI Governance'
        },
        'hugging face': {
            'patterns': [r'hugging\s*face', r'huggingface', r'transformers\s*library'],
            'display': 'Hugging Face'
        },
        
        # Cybersecurity - Enhanced patterns
        'cybersecurity': {
            'patterns': [r'cybersecurity', r'cyber\s*security', r'infosec', r'information\s*security'],
            'display': 'Cybersecurity'
        },
        'cissp': {
            'patterns': [r'cissp', r'certified\s*information\s*systems\s*security\s*professional'],
            'display': 'CISSP'
        },
        'security+': {
            'patterns': [r'security\s*\+', r'comptia\s*security', r'comptia\s*security\s*\+'],
            'display': 'Security+'
        },
        'ceh': {
            'patterns': [r'\bceh\b', r'certified\s*ethical\s*hacker'],
            'display': 'CEH'
        },
        'penetration testing': {
            'patterns': [r'penetration\s*testing', r'pen\s*test', r'pentesting', r'pentest'],
            'display': 'Penetration Testing'
        },
        'siem': {
            'patterns': [r'\bsiem\b', r'splunk', r'qradar', r'security\s*information\s*and\s*event'],
            'display': 'SIEM'
        },
        'ids/ips': {
            'patterns': [r'\bids\b', r'\bips\b', r'intrusion\s*detection', r'intrusion\s*prevention'],
            'display': 'IDS/IPS'
        },
        'vulnerability assessment': {
            'patterns': [r'vulnerability\s*assessment', r'vuln\s*scan', r'vulnerability\s*scanning', r'nessus', r'qualys'],
            'display': 'Vulnerability Assessment'
        },
        'security operations': {
            'patterns': [r'security\s*operations', r'\bsoc\b', r'security\s*operations\s*center'],
            'display': 'Security Operations'
        },
        'threat intelligence': {
            'patterns': [r'threat\s*intelligence', r'threat\s*hunting', r'threat\s*detection'],
            'display': 'Threat Intelligence'
        },
        'zero trust': {
            'patterns': [r'zero\s*trust', r'zero\s*trust\s*architecture'],
            'display': 'Zero Trust'
        },
        'kali linux': {
            'patterns': [r'kali\s*linux', r'\bkali\b'],
            'display': 'Kali Linux'
        },
        'wireshark': {
            'patterns': [r'wireshark'],
            'display': 'Wireshark'
        },
        'metasploit': {
            'patterns': [r'metasploit'],
            'display': 'Metasploit'
        },
        
        # Cloud Computing - Enhanced patterns
        'aws': {
            'patterns': [r'\baws\b', r'amazon\s*web\s*services', r'amazon\s*aws'],
            'display': 'AWS'
        },
        'azure': {
            'patterns': [r'\bazure\b', r'microsoft\s*azure', r'ms\s*azure'],
            'display': 'Azure'
        },
        'gcp': {
            'patterns': [r'\bgcp\b', r'google\s*cloud', r'google\s*cloud\s*platform'],
            'display': 'GCP'
        },
        'aws certified': {
            'patterns': [r'aws\s*certified', r'aws\s*certification', r'aws\s*solutions\s*architect', r'aws\s*developer\s*associate'],
            'display': 'AWS Certified'
        },
        'azure certified': {
            'patterns': [r'azure\s*certified', r'azure\s*certification', r'azure\s*administrator', r'azure\s*solutions\s*architect'],
            'display': 'Azure Certified'
        },
        'cloud architect': {
            'patterns': [r'cloud\s*architect', r'solutions\s*architect', r'cloud\s*solution\s*architect'],
            'display': 'Cloud Architect'
        },
        'lambda': {
            'patterns': [r'\blambda\b', r'aws\s*lambda', r'lambda\s*function', r'serverless\s*function'],
            'display': 'Lambda/Serverless'
        },
        's3': {
            'patterns': [r'\bs3\b', r'simple\s*storage\s*service', r'object\s*storage', r'aws\s*s3'],
            'display': 'S3'
        },
        'ec2': {
            'patterns': [r'\bec2\b', r'elastic\s*compute', r'elastic\s*compute\s*cloud', r'aws\s*ec2'],
            'display': 'EC2'
        },
        'cloudformation': {
            'patterns': [r'cloudformation', r'cloud\s*formation', r'infrastructure\s*as\s*code', r'\biac\b'],
            'display': 'CloudFormation/IaC'
        },
        'cloud security': {
            'patterns': [r'cloud\s*security', r'cloud\s*security\s*engineer'],
            'display': 'Cloud Security'
        },
        
        # DevOps & Infrastructure - Enhanced patterns
        'docker': {
            'patterns': [r'\bdocker\b', r'containerization', r'containerize', r'dockerfile'],
            'display': 'Docker'
        },
        'kubernetes': {
            'patterns': [r'kubernetes', r'\bk8s\b', r'kube'],
            'display': 'Kubernetes'
        },
        'terraform': {
            'patterns': [r'terraform', r'\btf\b'],
            'display': 'Terraform'
        },
        'ansible': {
            'patterns': [r'ansible'],
            'display': 'Ansible'
        },
        'jenkins': {
            'patterns': [r'jenkins'],
            'display': 'Jenkins'
        },
        'gitlab': {
            'patterns': [r'gitlab', r'gitlab\s*ci', r'gitlab\s*ci\s*cd'],
            'display': 'GitLab'
        },
        'github actions': {
            'patterns': [r'github\s*actions', r'gh\s*actions'],
            'display': 'GitHub Actions'
        },
        'cicd': {
            'patterns': [r'ci\s*cd', r'ci\s*/\s*cd', r'continuous\s*integration', r'continuous\s*delivery', r'continuous\s*deployment'],
            'display': 'CI/CD'
        },
        'prometheus': {
            'patterns': [r'prometheus'],
            'display': 'Prometheus'
        },
        'grafana': {
            'patterns': [r'grafana'],
            'display': 'Grafana'
        },
        'helm': {
            'patterns': [r'\bhelm\b', r'helm\s*chart'],
            'display': 'Helm'
        },
        'argocd': {
            'patterns': [r'argocd', r'argo\s*cd', r'argo\s*continuous\s*deployment'],
            'display': 'ArgoCD'
        },
        
        # Programming Languages - Enhanced patterns
        'javascript': {
            'patterns': [r'javascript', r'java\s*script', r'\bjs\b', r'ecmascript', r'es6', r'es2015'],
            'display': 'JavaScript'
        },
        'typescript': {
            'patterns': [r'typescript', r'type\s*script', r'\bts\b'],
            'display': 'TypeScript'
        },
        'java': {
            'patterns': [r'\bjava\b', r'java\s*8', r'java\s*11', r'java\s*17', r'jdk'],
            'display': 'Java'
        },
        'sql': {
            'patterns': [r'\bsql\b', r'structured\s*query\s*language', r't\s*sql', r'pl\s*sql'],
            'display': 'SQL'
        },
        'csharp': {
            'patterns': [r'c\s*#', r'csharp', r'c\s*sharp', r'\.net'],
            'display': 'C#'
        },
        'go': {
            'patterns': [r'\bgo\b', r'golang', r'go\s*lang'],
            'display': 'Go'
        },
        'rust': {
            'patterns': [r'\brust\b', r'rust\s*lang'],
            'display': 'Rust'
        },
        'php': {
            'patterns': [r'\bphp\b', r'php\s*7', r'php\s*8'],
            'display': 'PHP'
        },
        'ruby': {
            'patterns': [r'\bruby\b', r'ruby\s*on\s*rails'],
            'display': 'Ruby'
        },
        'swift': {
            'patterns': [r'\bswift\b', r'swift\s*ui'],
            'display': 'Swift'
        },
        'kotlin': {
            'patterns': [r'kotlin'],
            'display': 'Kotlin'
        },
        'scala': {
            'patterns': [r'scala'],
            'display': 'Scala'
        },
        'r': {
            'patterns': [r'\br\b', r'r\s*programming', r'r\s*language', r'rstudio'],
            'display': 'R'
        },
        
        # Modern Web Frameworks - Enhanced patterns
        'react': {
            'patterns': [r'\breact\b', r'reactjs', r'react\s*js', r'react\s*native'],
            'display': 'React'
        },
        'nextjs': {
            'patterns': [r'next\s*js', r'nextjs', r'next\.js'],
            'display': 'Next.js'
        },
        'angular': {
            'patterns': [r'\bangular\b', r'angularjs', r'angular\s*js', r'angular\s*2', r'angular\s*4'],
            'display': 'Angular'
        },
        'vue': {
            'patterns': [r'\bvue\b', r'vuejs', r'vue\s*js', r'vue\.js'],
            'display': 'Vue.js'
        },
        'svelte': {
            'patterns': [r'svelte', r'sveltekit'],
            'display': 'Svelte'
        },
        'nodejs': {
            'patterns': [r'node\s*js', r'nodejs', r'node\.js', r'\bnode\b'],
            'display': 'Node.js'
        },
        'express': {
            'patterns': [r'\bexpress\b', r'expressjs', r'express\s*js'],
            'display': 'Express'
        },
        'django': {
            'patterns': [r'django'],
            'display': 'Django'
        },
        'flask': {
            'patterns': [r'flask'],
            'display': 'Flask'
        },
        'fastapi': {
            'patterns': [r'fastapi', r'fast\s*api'],
            'display': 'FastAPI'
        },
        'spring boot': {
            'patterns': [r'spring\s*boot', r'spring\s*framework', r'spring\s*mvc'],
            'display': 'Spring Boot'
        },
        
        # Databases - Enhanced patterns
        'postgresql': {
            'patterns': [r'postgresql', r'postgres', r'postgre\s*sql'],
            'display': 'PostgreSQL'
        },
        'mongodb': {
            'patterns': [r'mongodb', r'mongo\s*db', r'\bmongo\b'],
            'display': 'MongoDB'
        },
        'redis': {
            'patterns': [r'redis'],
            'display': 'Redis'
        },
        'mysql': {
            'patterns': [r'mysql', r'my\s*sql'],
            'display': 'MySQL'
        },
        'dynamodb': {
            'patterns': [r'dynamodb', r'dynamo\s*db'],
            'display': 'DynamoDB'
        },
        'elasticsearch': {
            'patterns': [r'elasticsearch', r'elastic\s*search', r'elk\s*stack'],
            'display': 'Elasticsearch'
        },
        'cassandra': {
            'patterns': [r'cassandra', r'apache\s*cassandra'],
            'display': 'Cassandra'
        },
        'neo4j': {
            'patterns': [r'neo4j', r'graph\s*database'],
            'display': 'Neo4j'
        },
        
        # Data Engineering & Analytics - Enhanced patterns
        'data science': {
            'patterns': [r'data\s*science', r'data\s*scientist'],
            'display': 'Data Science'
        },
        'pandas': {
            'patterns': [r'pandas', r'pandas\s*library'],
            'display': 'Pandas'
        },
        'numpy': {
            'patterns': [r'numpy', r'numerical\s*python'],
            'display': 'NumPy'
        },
        'spark': {
            'patterns': [r'apache\s*spark', r'\bspark\b', r'pyspark'],
            'display': 'Apache Spark'
        },
        'airflow': {
            'patterns': [r'airflow', r'apache\s*airflow'],
            'display': 'Airflow'
        },
        'kafka': {
            'patterns': [r'\bkafka\b', r'apache\s*kafka'],
            'display': 'Kafka'
        },
        'databricks': {
            'patterns': [r'databricks'],
            'display': 'Databricks'
        },
        'snowflake': {
            'patterns': [r'snowflake'],
            'display': 'Snowflake'
        },
        'tableau': {
            'patterns': [r'tableau'],
            'display': 'Tableau'
        },
        'power bi': {
            'patterns': [r'power\s*bi', r'powerbi'],
            'display': 'Power BI'
        },
        'etl': {
            'patterns': [r'\betl\b', r'extract\s*transform\s*load', r'data\s*pipeline'],
            'display': 'ETL'
        },
        
        # Essential Modern Tools - Enhanced patterns
        'git': {
            'patterns': [r'\bgit\b', r'version\s*control', r'source\s*control'],
            'display': 'Git'
        },
        'github': {
            'patterns': [r'github', r'git\s*hub'],
            'display': 'GitHub'
        },
        'vscode': {
            'patterns': [r'vscode', r'visual\s*studio\s*code', r'vs\s*code'],
            'display': 'VSCode'
        },
        'postman': {
            'patterns': [r'postman'],
            'display': 'Postman'
        },
        'jira': {
            'patterns': [r'jira', r'jira\s*software'],
            'display': 'Jira'
        },
        'linux': {
            'patterns': [r'\blinux\b', r'ubuntu', r'centos', r'redhat', r'unix'],
            'display': 'Linux'
        },
        
        # API & Architecture - Enhanced patterns
        'rest': {
            'patterns': [r'rest\s*api', r'restful', r'\brest\b'],
            'display': 'REST API'
        },
        'graphql': {
            'patterns': [r'graphql', r'graph\s*ql'],
            'display': 'GraphQL'
        },
        'microservices': {
            'patterns': [r'microservices', r'micro\s*services', r'microservice\s*architecture'],
            'display': 'Microservices'
        },
        'api design': {
            'patterns': [r'api\s*design', r'api\s*development', r'api\s*architecture'],
            'display': 'API Design'
        },
        'grpc': {
            'patterns': [r'grpc', r'g\s*rpc'],
            'display': 'gRPC'
        },
        'websocket': {
            'patterns': [r'websocket', r'web\s*socket'],
            'display': 'WebSocket'
        },
        
        # Methodologies - Enhanced patterns
        'agile': {
            'patterns': [r'agile', r'agile\s*methodology', r'agile\s*development'],
            'display': 'Agile'
        },
        'scrum': {
            'patterns': [r'scrum', r'scrum\s*master', r'scrum\s*methodology'],
            'display': 'Scrum'
        },
        'devops': {
            'patterns': [r'devops', r'dev\s*ops'],
            'display': 'DevOps'
        },
        'tdd': {
            'patterns': [r'\btdd\b', r'test\s*driven', r'test\s*driven\s*development'],
            'display': 'TDD'
        },
    }
    
    found_keywords = {}
    for skill_key, skill_data in skill_database.items():
        patterns = skill_data['patterns']
        display_name = skill_data['display']
        
        for pattern in patterns:
            if re.search(pattern, text_lower):
                found_keywords[skill_key] = display_name
                if debug:
                    print(f"   ✓ Found: {display_name} (pattern: {pattern})")
                break
    
    return found_keywords

def calculate_skill_tier(skills_dict):
    """Calculate skill tier based on 2024-2025 market value"""
    skills = set(skills_dict.keys())
    
    # HIGH-GROWTH TIER (Explosive demand, premium salaries)
    tier_1_skills = {
        'machine learning', 'deep learning', 'artificial intelligence', 'tensorflow',
        'pytorch', 'nlp', 'generative ai', 'prompt engineering', 'ai governance',
        'cybersecurity', 'cissp', 'security+', 'ceh', 'penetration testing',
        'aws', 'azure', 'gcp', 'aws certified', 'azure certified', 'cloud architect',
        'kubernetes', 'docker', 'terraform'
    }
    
    # HIGH-DEMAND TIER (Strong market demand)
    tier_2_skills = {
        'python', 'javascript', 'typescript', 'react', 'nodejs',
        'postgresql', 'mongodb', 'redis', 'git', 'cicd',
        'data science', 'devops', 'microservices', 'graphql'
    }
    
    # SUPPORTING TIER (Valuable but common)
    tier_3_skills = {
        'java', 'csharp', 'sql', 'angular', 'vue',
        'mysql', 'linux', 'rest', 'agile', 'scrum'
    }
    
    tier_1_matched = skills & tier_1_skills
    tier_2_matched = skills & tier_2_skills
    tier_3_matched = skills & tier_3_skills
    
    return {
        'tier_1': len(tier_1_matched),
        'tier_2': len(tier_2_matched),
        'tier_3': len(tier_3_matched),
        'tier_1_skills': [skills_dict[s] for s in tier_1_matched],
        'tier_2_skills': [skills_dict[s] for s in tier_2_matched]
    }

def extract_portfolio_indicators(text):
    """Extract portfolio and practical experience indicators"""
    text_lower = normalize_text(text)
    indicators = {
        'github': 0,
        'portfolio': 0,
        'open_source': 0,
        'projects': 0,
        'deployed': 0,
        'freelance': 0,
        'hackathon': 0,
        'contribution': 0
    }
    
    patterns = {
        'github': [r'github\s*com', r'github\s*profile', r'github\s*repository', r'git\s*hub'],
        'portfolio': [r'portfolio', r'personal\s*website', r'projects\s*:', r'project\s*portfolio'],
        'open_source': [r'open\s*source', r'open\s*source', r'oss\s*contribution', r'contributor'],
        'projects': [r'\d+\s*\+?\s*projects', r'built\s*.*\s*project', r'developed\s*.*\s*application', r'personal\s*project'],
        'deployed': [r'deployed', r'production', r'live\s*application', r'production\s*environment'],
        'freelance': [r'freelance', r'upwork', r'fiverr', r'contractor', r'independent\s*contractor'],
        'hackathon': [r'hackathon', r'coding\s*competition', r'hack\s*a\s*thon'],
        'contribution': [r'contributed\s*to', r'contributor', r'pull\s*request', r'pr\s*merged', r'code\s*review']
    }
    
    for category, pattern_list in patterns.items():
        for pattern in pattern_list:
            if re.search(pattern, text_lower):
                indicators[category] = 1
                break
    
    return indicators

def extract_high_value_certifications(text):
    """Extract high-ROI certifications based on 2024-2025 data"""
    text_lower = normalize_text(text)
    
    high_roi_certs = {
        # Top tier ($160K-$200K+ impact)
        'aws certified solutions architect': 3.0,
        'aws security specialty': 3.0,
        'cissp': 3.0,
        
        # High value ($130K-$160K)
        'aws certified': 2.5,
        'azure solutions architect': 2.5,
        'google cloud certified': 2.5,
        'ceh': 2.0,
        'ccnp': 2.0,
        
        # Good value ($100K-$130K)
        'security+': 1.5,
        'security plus': 1.5,
        'aws cloud practitioner': 1.5,
        'azure administrator': 1.5,
        'pmp': 1.5,
        'ccna': 1.5,
        
        # Entry level ($80K-$100K)
        'comptia a+': 1.0,
        'comptia a plus': 1.0,
        'comptia network+': 1.0,
        'comptia network plus': 1.0,
        'itil': 1.0,
    }
    
    found_certs = []
    total_value = 0
    
    for cert, value in high_roi_certs.items():
        cert_pattern = cert.replace('+', r'\s*\+|\s*plus')
        if re.search(cert_pattern, text_lower):
            found_certs.append({'name': cert.title(), 'value': value})
            total_value += value
    
    return found_certs, total_value

def extract_experience_years(text):
    """Extract years of experience with enhanced pattern matching"""
    text_lower = normalize_text(text)
    patterns = [
        r'(\d+)\s*\+?\s*(?:years?|yrs?)\s+(?:of\s+)?(?:professional\s+)?(?:work\s+)?experience',
        r'(\d+)\s*\+?\s*(?:years?|yrs?)\s+in',
        r'experience\s*:\s*(\d+)\s*\+?\s*(?:years?|yrs?)',
        r'(\d+)\s*\+?\s*(?:years?|yrs?)\s+(?:as|working)',
        r'over\s+(\d+)\s+(?:years?|yrs?)',
        r'(\d{4})\s*[-–]\s*(?:present|current|\d{4})',
    ]
    
    years = []
    for pattern in patterns[:-1]:
        matches = re.findall(pattern, text_lower)
        years.extend([int(m) for m in matches if m.isdigit() and 0 < int(m) <= 50])
    
    # Handle date ranges
    date_ranges = re.findall(r'(\d{4})\s*[-–]\s*(?:present|current|(\d{4}))', text_lower)
    for start, end in date_ranges:
        start_year = int(start)
        end_year = int(end) if end else 2025
        if 1970 <= start_year <= 2025 and start_year < end_year <= 2025:
            duration = end_year - start_year
            if duration <= 50:
                years.append(duration)
    
    return max(years) if years else 0

def extract_education_level(text):
    """Extract highest education level"""
    text_lower = normalize_text(text)
    education_levels = {
        'phd': 5, 'ph d': 5, 'doctorate': 5, 'doctoral': 5,
        'master': 4, 'masters': 4, "master's": 4, 'msc': 4, 'm sc': 4, 'mba': 4, 'm s': 4,
        'bachelor': 3, 'bachelors': 3, "bachelor's": 3, 'bsc': 3, 'b sc': 3,
        'ba\\b': 3, 'b a': 3, 'bs\\b': 3, 'b s': 3, 'bsit': 3, 'b tech': 3,
        'associate': 2, 'diploma': 1,
    }
    
    highest_level = 0
    found_degree = None
    for degree, level in education_levels.items():
        if re.search(degree, text_lower):
            if level > highest_level:
                highest_level = level
                found_degree = degree.replace('\\b', '').strip()
    
    return highest_level, found_degree

def score_resume(job_description, resume_text, resume_name):
    """
    REFINED: Enhanced scoring with consistent keyword extraction
    Addresses biases by ensuring all candidates are evaluated equally
    """
    print(f"\n{'='*60}")
    print(f"ANALYZING: {resume_name}")
    print(f"{'='*60}")
    
    clean_resume = remove_personal_info(resume_text)
    clean_job = remove_personal_info(job_description)
    
    # Extract keywords with consistent methodology
    job_keywords = extract_comprehensive_keywords(job_description, debug=False)
    resume_keywords = extract_comprehensive_keywords(resume_text, debug=False)
    
    print(f"\n🎯 KEYWORD ANALYSIS:")
    print(f"   Job requires: {len(job_keywords)} skills")
    print(f"   Resume has: {len(resume_keywords)} skills")
    
    # Calculate keyword match using normalized keys
    if job_keywords:
        matched_keys = set(job_keywords.keys()) & set(resume_keywords.keys())
        keyword_match = len(matched_keys) / len(job_keywords)
        matched_display = [job_keywords[k] for k in matched_keys]
        missing_keys = set(job_keywords.keys()) - set(resume_keywords.keys())
        missing_display = [job_keywords[k] for k in missing_keys]
        print(f"   Matched: {len(matched_keys)}/{len(job_keywords)} ({keyword_match:.1%})")
        print(f"   Matched skills: {', '.join(list(matched_display)[:5])}")
    else:
        keyword_match = 0.0
        matched_keys = set()
        matched_display = []
        missing_display = []
    
    # Skill tier analysis
    skill_tiers = calculate_skill_tier(resume_keywords)
    tier_bonus = (
        skill_tiers['tier_1'] * 0.05 +  # 5% per high-growth skill
        skill_tiers['tier_2'] * 0.02     # 2% per high-demand skill
    )
    tier_bonus = min(tier_bonus, 0.25)  # Cap at 25%
    
    print(f"\n⭐ SKILL TIER ANALYSIS:")
    print(f"   High-Growth Skills: {skill_tiers['tier_1']}")
    if skill_tiers['tier_1_skills']:
        print(f"      → {', '.join(skill_tiers['tier_1_skills'][:5])}")
    print(f"   High-Demand Skills: {skill_tiers['tier_2']}")
    if skill_tiers['tier_2_skills']:
        print(f"      → {', '.join(skill_tiers['tier_2_skills'][:5])}")
    print(f"   Tier Bonus: +{tier_bonus*100:.1f}%")
    
    # Portfolio indicators
    portfolio = extract_portfolio_indicators(resume_text)
    portfolio_score = sum(portfolio.values()) / 8  # Normalize to 0-1
    portfolio_bonus = portfolio_score * 0.15  # Up to 15% bonus
    
    print(f"\n💼 PORTFOLIO INDICATORS:")
    print(f"   GitHub: {'✓' if portfolio['github'] else '✗'}")
    print(f"   Projects: {'✓' if portfolio['projects'] else '✗'}")
    print(f"   Deployed Apps: {'✓' if portfolio['deployed'] else '✗'}")
    print(f"   Open Source: {'✓' if portfolio['open_source'] else '✗'}")
    print(f"   Portfolio Score: {portfolio_score:.1%}")
    print(f"   Portfolio Bonus: +{portfolio_bonus*100:.1f}%")
    
    # High-value certifications
    certs, cert_value = extract_high_value_certifications(resume_text)
    cert_bonus = min(cert_value * 0.03, 0.15)  # Up to 15% bonus
    
    print(f"\n🏆 CERTIFICATIONS:")
    if certs:
        for cert in certs[:3]:
            print(f"   {cert['name']} (Value: {cert['value']}x)")
        print(f"   Total Value: {cert_value:.1f}x")
    else:
        print(f"   No high-value certifications found")
    print(f"   Cert Bonus: +{cert_bonus*100:.1f}%")
    
    # TF-IDF similarity with improved parameters
    try:
        vectorizer = TfidfVectorizer(
            stop_words='english',
            max_features=500,
            ngram_range=(1, 3),
            min_df=1,
            token_pattern=r'(?u)\b\w+\b'
        )
        tfidf_matrix = vectorizer.fit_transform([clean_job, clean_resume])
        similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
        print(f"\n📊 SEMANTIC SIMILARITY: {similarity:.1%}")
    except Exception as e:
        similarity = 0.0
        print(f"\n📊 SEMANTIC SIMILARITY: Unable to calculate ({e})")
    
    # Experience scoring
    job_experience = extract_experience_years(job_description)
    resume_experience = extract_experience_years(resume_text)
    
    print(f"\n💼 EXPERIENCE:")
    print(f"   Required: {job_experience} years")
    print(f"   Candidate: {resume_experience} years")
    
    # Refined experience scoring logic
    if job_experience == 0:
        # No specific requirement
        if resume_experience >= 3:
            exp_score = 1.0
        elif resume_experience > 0:
            exp_score = 0.7 + (resume_experience / 3) * 0.3
        else:
            exp_score = 0.5  # No experience but no requirement either
    elif 1 <= job_experience <= 3:
        # Entry-level paradox handling
        if resume_experience >= job_experience:
            exp_score = 1.0
        elif resume_experience == 0 and portfolio_score >= 0.5:
            exp_score = 0.75  # Strong portfolio compensates
        elif resume_experience == 0 and portfolio_score >= 0.3:
            exp_score = 0.6   # Some portfolio evidence
        elif resume_experience == 0:
            exp_score = 0.4   # Entry-level consideration
        else:
            exp_score = 0.85  # Has some experience
    else:
        # Mid to senior level
        if resume_experience >= job_experience:
            exp_score = 1.0
        elif resume_experience >= job_experience * 0.75:
            exp_score = 0.9
        elif resume_experience >= job_experience * 0.5:
            exp_score = 0.75
        else:
            exp_score = max(resume_experience / job_experience, 0.3)
    
    print(f"   Experience Score: {exp_score:.1%}")
    
    # Education
    job_education, _ = extract_education_level(job_description)
    resume_education, resume_degree = extract_education_level(resume_text)
    
    if job_education > 0:
        if resume_education >= job_education:
            edu_score = 1.0
        elif resume_education >= job_education - 1:
            edu_score = 0.85
        else:
            edu_score = max(resume_education / job_education, 0.5)
    else:
        # No specific requirement
        edu_score = min(resume_education / 3.0, 1.0) if resume_education > 0 else 0.6
    
    print(f"\n🎓 EDUCATION:")
    print(f"   Level: {resume_education}/5 ({resume_degree or 'Not specified'})")
    print(f"   Education Score: {edu_score:.1%}")
    
    # REFINED WEIGHTS (balanced for fair comparison)
    weights = {
        'keyword_match': 0.30,       # Primary: skill alignment
        'semantic_similarity': 0.20,  # Context understanding
        'experience': 0.16,           # Adjusted for market reality
        'education': 0.08,            # Reduced for skills-based hiring
        'skill_tier': 0.12,           # High-growth specialization
        'portfolio': 0.10,            # Practical demonstration (increased)
        'certifications': 0.04        # Market-validated skills
    }
    
    # Calculate base score
    base_score = (
        keyword_match * weights['keyword_match'] +
        similarity * weights['semantic_similarity'] +
        exp_score * weights['experience'] +
        edu_score * weights['education'] +
        (tier_bonus / 0.25) * weights['skill_tier'] +
        portfolio_score * weights['portfolio'] +
        (cert_bonus / 0.15) * weights['certifications']
    )
    
    overall_score = min(base_score * 100, 100)
    
    print(f"\n{'='*60}")
    print(f"🎯 FINAL SCORE: {overall_score:.1f}%")
    print(f"{'='*60}\n")
    
    # Generate insights
    strengths = []
    
    # High-growth specialization strength
    if skill_tiers['tier_1'] >= 3:
        strengths.append(f"Strong high-growth specialization: {', '.join(skill_tiers['tier_1_skills'][:3])}")
    elif skill_tiers['tier_1'] >= 1:
        strengths.append(f"Has {skill_tiers['tier_1']} high-demand specialization(s): {', '.join(skill_tiers['tier_1_skills'])}")
    
    # Portfolio strength
    if portfolio_score >= 0.5:
        portfolio_items = [k.replace('_', ' ').title() for k, v in portfolio.items() if v == 1]
        strengths.append(f"Strong portfolio evidence: {', '.join(portfolio_items[:3])}")
    elif portfolio_score >= 0.25:
        portfolio_items = [k.replace('_', ' ').title() for k, v in portfolio.items() if v == 1]
        strengths.append(f"Portfolio indicators: {', '.join(portfolio_items[:2])}")
    
    # Certification strength
    if len(certs) >= 2:
        strengths.append(f"Multiple certifications: {', '.join([c['name'] for c in certs[:2]])}")
    elif len(certs) == 1:
        strengths.append(f"Holds {certs[0]['name']}")
    
    # Experience strength
    if resume_experience >= job_experience and resume_experience > 0:
        strengths.append(f"{resume_experience} years experience (meets/exceeds {job_experience} year requirement)")
    elif resume_experience > 0:
        strengths.append(f"{resume_experience} years professional experience")
    
    # Keyword match strength
    if keyword_match >= 0.7:
        strengths.append(f"Excellent skill match: {int(keyword_match*100)}% of required skills")
    elif keyword_match >= 0.5:
        strengths.append(f"Strong skill match: {int(keyword_match*100)}% of required skills")
    elif keyword_match >= 0.3:
        strengths.append(f"Good skill alignment: {int(keyword_match*100)}% of required skills")
    
    # Skill breadth
    if len(resume_keywords) >= 25:
        strengths.append(f"Comprehensive technical skillset ({len(resume_keywords)} skills)")
    elif len(resume_keywords) >= 15:
        strengths.append(f"Diverse technical skillset ({len(resume_keywords)} skills)")
    
    if not strengths:
        strengths.append("Demonstrates relevant technical background")
    
    # Market-aligned justification
    justification_parts = []
    if job_keywords:
        justification_parts.append(f"{len(matched_keys)}/{len(job_keywords)} required skills matched")
    if skill_tiers['tier_1'] > 0:
        justification_parts.append(f"{skill_tiers['tier_1']} high-growth specializations")
    if portfolio_score > 0.3:
        justification_parts.append("demonstrated portfolio")
    if cert_value > 0:
        justification_parts.append(f"{len(certs)} certification(s)")
    
    justification = "Evaluation basis: " + ", ".join(justification_parts) if justification_parts else "Based on comprehensive skill analysis"
    
    return {
        'name': resume_name,
        'overall_score': round(overall_score, 1),
        'matched_skills': sorted(matched_display)[:15],
        'missing_skills': sorted(missing_display)[:10],
        'strengths': strengths[:6],
        'justification': justification,
        'scores': {
            'semantic': round(similarity * 100, 1),
            'keywords': round(keyword_match * 100, 1),
            'experience': round(exp_score * 100, 1),
            'education': round(edu_score * 100, 1),
            'specialization': round((tier_bonus / 0.25) * 100, 1),
            'portfolio': round(portfolio_score * 100, 1),
            'certifications': round((cert_bonus / 0.15) * 100, 1)
        },
        'details': {
            'experience_years': resume_experience,
            'education_level': resume_degree or 'Not specified',
            'certifications': [c['name'] for c in certs[:3]] if certs else ['None found'],
            'total_skills': len(resume_keywords),
            'high_growth_skills': skill_tiers['tier_1'],
            'portfolio_indicators': {k: bool(v) for k, v in portfolio.items()},
            'all_skills': sorted([resume_keywords[k] for k in resume_keywords])
        }
    }

@csrf_exempt
def screen_resumes(request):
    """Process and screen resumes against job description"""
    if request.method != 'POST':
        return JsonResponse({'error': 'Method not allowed'}, status=405)
    
    try:
        job_description = request.POST.get('job_description', '').strip()
        
        if not job_description or len(job_description) < 20:
            return JsonResponse({
                'error': 'Please provide a detailed job description (at least 20 characters)'
            }, status=400)
        
        print(f"\n{'#'*60}")
        print(f"JOB DESCRIPTION: {len(job_description)} characters")
        print(f"{'#'*60}\n")
        
        resumes = []
        files = request.FILES.getlist('resume_files')
        
        for file in files:
            filename = file.name
            text = None
            
            print(f"\n📁 Processing: {filename}")
            
            if filename.lower().endswith('.pdf'):
                text = extract_text_from_pdf(file)
            elif filename.lower().endswith('.docx'):
                text = extract_text_from_docx(file)
            elif filename.lower().endswith('.txt'):
                text = file.read().decode('utf-8', errors='ignore')
            
            if text and len(text.strip()) > 50:
                resumes.append({'name': filename, 'text': text})
            else:
                print(f"   ⚠️  Skipped {filename}: Insufficient content")
        
        manual_texts = request.POST.getlist('manual_resumes[]')
        for idx, text in enumerate(manual_texts):
            if text and len(text.strip()) > 50:
                resumes.append({'name': f'Resume {idx + 1}', 'text': text})
        
        if not resumes:
            return JsonResponse({
                'error': 'Please upload at least one valid resume with sufficient content'
            }, status=400)
        
        print(f"\n✅ Successfully loaded {len(resumes)} resume(s)\n")
        
        scored_resumes = []
        for resume in resumes:
            try:
                score_data = score_resume(job_description, resume['text'], resume['name'])
                scored_resumes.append(score_data)
            except Exception as e:
                print(f"❌ Error scoring {resume['name']}: {str(e)}")
                import traceback
                traceback.print_exc()
        
        if not scored_resumes:
            return JsonResponse({
                'error': 'Failed to score any resumes. Please check file formats and content.'
            }, status=500)
        
        scored_resumes.sort(key=lambda x: x['overall_score'], reverse=True)
        
        print(f"\n{'='*60}")
        print(f"RANKING SUMMARY:")
        for i, resume in enumerate(scored_resumes, 1):
            print(f"{i}. {resume['name']}: {resume['overall_score']}%")
        print(f"{'='*60}\n")
        
        return JsonResponse({
            'success': True,
            'total_candidates': len(scored_resumes),
            'results': scored_resumes
        })
    
    except Exception as e:
        import traceback
        error_trace = traceback.format_exc()
        print(f"\n❌ CRITICAL ERROR:\n{error_trace}")
        return JsonResponse({
            'error': f'Processing error: {str(e)}',
            'details': 'Check server logs for full traceback'
        }, status=500)