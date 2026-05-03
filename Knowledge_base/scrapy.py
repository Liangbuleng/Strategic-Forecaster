import requests
from bs4 import BeautifulSoup
import json
import os
import time
import random
from urllib.parse import urlparse
import yaml

def load_config(config_file="config.yml"):
    """加载配置文件"""
    with open(config_file, "r") as conf:
        config = yaml.safe_load(conf)
    return config

def search_with_serpapi(query, api_key, max_results=10):
    """
    使用SerpAPI进行搜索
    
    Args:
        query: 搜索关键词
        api_key: SerpAPI密钥
        max_results: 最大结果数量
        
    Returns:
        搜索结果列表
    """
    base_url = "https://serpapi.com/search"
    params = {
        'q': query,
        'api_key': api_key,
        'num': max_results
    }
    
    try:
        response = requests.get(base_url, params=params)
        response.raise_for_status()
        data = response.json()
        
        results = []
        if 'organic_results' in data:
            for item in data['organic_results'][:max_results]:
                results.append({
                    'title': item.get('title', ''),
                    'url': item.get('link', ''),
                    'summary': item.get('snippet', '')
                })
                
        return results
    except Exception as e:
        print(f"SerpAPI调用出错: {e}")
        return []
def fetch_webpage_content(url, timeout=30):
    """
    获取网页内容
    
    Args:
        url: 网页URL
        timeout: 请求超时时间(秒)
        
    Returns:
        提取的网页纯文本内容，如果为空则包含原因说明
    """
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/138.0.0.0 Safari/537.36 Edg/138.0.0.0"
        }
        response = requests.get(url, headers=headers, timeout=timeout)
        response.raise_for_status()
        
        # 检测编码
        if response.encoding == 'ISO-8859-1':
            response.encoding = response.apparent_encoding
            
        # 使用BeautifulSoup解析HTML
        soup = BeautifulSoup(response.text, 'html.parser')
        
        # 保存原始HTML长度以便分析
        original_html_length = len(response.text)
        
        # 删除脚本和样式元素
        for script in soup(["script", "style", "nav", "footer", "header"]):
            script.decompose()
            
        # 提取文本
        text = soup.get_text(separator='\n', strip=True)
        
        # 清理文本
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        text = '\n'.join(lines)
        
        # 检查文本是否为空，并提供原因
        if not text:
            if original_html_length == 0:
                return "页面内容为空：服务器返回了一个空页面"
            elif len(soup.text) == 0:
                return "页面内容为空：HTML页面不包含文本内容"
            else:
                return "页面内容为空：清理后没有有效的文本内容（可能只有脚本、样式或已移除的元素）"
        
        return text
    except requests.exceptions.HTTPError as e:
        return f"HTTP错误：{e}（状态码：{e.response.status_code}）"
    except requests.exceptions.ConnectionError:
        return "连接错误：无法连接到服务器"
    except requests.exceptions.Timeout:
        return f"超时错误：请求超过{timeout}秒未响应"
    except requests.exceptions.TooManyRedirects:
        return "重定向错误：请求超过最大重定向次数"
    except Exception as e:
        return f"获取网页内容失败：{e}"

def save_to_file(content, filename, directory="crawled_data"):
    """
    将内容保存到文件
    
    Args:
        content: 要保存的内容
        filename: 文件名
        directory: 保存目录
    """
    # 创建目录
    os.makedirs(directory, exist_ok=True)
    
    # 确保文件名有效
    filename = "".join(c for c in filename if c.isalnum() or c in " ._-").strip()
    if not filename:
        filename = "webpage"
    
    # 添加txt扩展名
    if not filename.endswith(".txt"):
        filename += ".txt"
    
    filepath = os.path.join(directory, filename)
    
    # 保存内容
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(content)
    
    return filepath

def generate_filename_from_url(url, title=None):
    """
    从URL和标题生成文件名
    
    Args:
        url: 网页URL
        title: 网页标题
        
    Returns:
        生成的文件名
    """
    if title and title.strip():
        # 使用标题作为文件名
        filename = title[:50]  # 限制长度
    else:
        # 从URL生成文件名
        parsed_url = urlparse(url)
        path = parsed_url.path.strip("/")
        if path:
            filename = path.replace("/", "_")[-50:]
        else:
            filename = parsed_url.netloc.replace(".", "_")
    
    # 确保文件名有效
    filename = "".join(c for c in filename if c.isalnum() or c in " ._-").strip()
    if not filename:
        filename = "webpage"
        
    return filename

def crawl_and_save_webpages(query, api_key, max_results=10, output_dir="crawled_data"):
    """
    爬取特定检索词的网页并保存为TXT文件
    
    Args:
        query: 搜索关键词
        api_key: DeepSeek API密钥
        max_results: 最大搜索结果数量
        output_dir: 输出目录
        
    Returns:
        保存的文件路径列表
    """
    print(f"开始搜索关键词: '{query}'")
    search_results = search_with_serpapi(query, api_key, max_results)
    
    if not search_results:
        print("未找到搜索结果")
        return []
    
    print(f"找到 {len(search_results)} 个搜索结果")
    saved_files = []
    
    for i, result in enumerate(search_results):
        title = result.get("title", "")
        url = result.get("url", "")
        
        if not url:
            continue
            
        print(f"[{i+1}/{len(search_results)}] 正在爬取: {title} ({url})")
        
        try:
            # 获取网页内容
            content = fetch_webpage_content(url)
            
            if not content:
                print(f"  - 未能获取内容，跳过")
                continue
                
            # 生成文件名
            filename = generate_filename_from_url(url, title)
            
            # 添加元数据到内容
            metadata = f"标题: {title}\n来源: {url}\n检索词: {query}\n爬取时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n"
            content_with_metadata = metadata + content
            
            # 保存内容
            filepath = save_to_file(content_with_metadata, filename, output_dir)
            saved_files.append(filepath)
            
            print(f"  - 已保存到: {filepath}")
            
            # 添加随机延迟避免被封
            delay = random.uniform(1, 3)
            time.sleep(delay)
            
        except Exception as e:
            print(f"  - 处理失败: {e}")
    
    print(f"\n完成! 成功保存了 {len(saved_files)}/{len(search_results)} 个网页")
    return saved_files

def main():
    """主函数"""
    try:
        # 加载配置文件
        config = load_config()
        api_key = config.get("serpapi_key", "")
        
        if not api_key:
            api_key = input("请输入你的DeepSeek API密钥: ")
        
        # 获取用户输入
        query = input("请输入要搜索的关键词: ")
        max_results = int(input("请输入需要爬取的最大结果数量 (默认10): ") or 10)
        output_dir = input("请输入保存结果的目录 (默认'crawled_data'): ") or "crawled_data"
        
        # 执行爬取
        saved_files = crawl_and_save_webpages(query, api_key, max_results, output_dir)
        
        if saved_files:
            print(f"\n所有文件已保存到目录: {os.path.abspath(output_dir)}")
            
            # 创建汇总文件
            summary_file = os.path.join(output_dir, f"汇总_{query}_{time.strftime('%Y%m%d_%H%M%S')}.txt")
            with open(summary_file, "w", encoding="utf-8") as f:
                f.write(f"# 关于 '{query}' 的搜索结果汇总\n\n")
                f.write(f"搜索时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"共爬取 {len(saved_files)} 个网页\n\n")
                
                # 合并所有文件内容
                for i, filepath in enumerate(saved_files):
                    with open(filepath, "r", encoding="utf-8") as source:
                        content = source.read()
                        f.write(f"## 结果 {i+1}\n\n")
                        f.write(content)
                        f.write("\n\n" + "-"*80 + "\n\n")
            
            print(f"已创建汇总文件: {summary_file}")
        
    except Exception as e:
        print(f"执行过程中出错: {e}")

if __name__ == "__main__":
    main()
